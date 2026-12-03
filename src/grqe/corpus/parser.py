import html
import re
from collections import defaultdict
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, ClassVar, Iterable, Optional

from grqe.util import get_linecount, progress, static_vars, tree_files

XML_NAME_START_CHAR = r'[_:a-zA-Z\u2070-\u218F\u2C00-\u2FEF\u3001-\uD7FF\uF900-\uFDCF\uFDF0-\uFFFD]'
XML_NAME_CHAR = fr'(?:{XML_NAME_START_CHAR}|[\-.0-9\u00B7\u0300-\u036F\u203F-\u2040])'
XML_NAME = fr'(?:{XML_NAME_START_CHAR}{XML_NAME_CHAR}*)'

XML_ATTRIBUTE_REGEX = re.compile(fr'({XML_NAME}) *= *"([^"]*)"')


def extract_opening_tag(tag: str) -> tuple[str, dict[str, bytes]]:
    end_of_name = tag.find(' ')
    if end_of_name == -1:
        end_of_tag = tag.rfind('>')
        return tag[1:end_of_tag], {}
    else:
        attributes = {
            match.group(1): html.unescape(match.group(2)).encode()
            for match in XML_ATTRIBUTE_REGEX.finditer(tag, end_of_name)
        }
        return tag[1:end_of_name], attributes


@dataclass(frozen=True)
class CorpusHandler:
    on_token: Callable[[int, dict[str, bytes]], None]
    on_span: Callable[[str, int, int, dict[str, bytes]], None]


class VrtParser:
    NO_VALUE: ClassVar[bytes] = b''

    columns: list[str]
    spans: dict[str, set[str]]
    files: list[tuple[Path, int]]

    def __init__(self, columns: list[str]):
        self.columns = columns
        self.spans = {}
        self.files = []

    def prepare(self, files: Iterable[Path], spans: Optional[dict[str, set[str]]] = None) -> dict[str, set[str]]:
        all_files = tree_files(files, {'.vrt'})

        if spans is not None:
            self.spans = spans
            self.files = [(file, get_linecount(file)) for file in all_files]
        else:

            discovered_spans = defaultdict(set)
            for file in all_files:
                lineno = 0
                with suppress(IOError), open(file) as f:
                    for line in f:
                        lineno += 1

                        if line[0] == '<' and line[1] not in '!?/':
                            span_name, attributes = extract_opening_tag(line)
                            discovered_spans[span_name].update(attributes.keys())
                self.files.append((file, lineno))

            self.spans.update(discovered_spans)

        return self.spans

    def process(self, callback: CorpusHandler) -> int:
        token_count = 0
        for file, line_count in self.files:
            token_count = self._parse_vrt(file, line_count, token_count, callback)
        return token_count

    @static_vars(reported=set())
    def _report_inconsistency(self, file: Path, lineno: Optional[int], msg: str, *args: Any):
        message = msg % args
        if message in self._report_inconsistency.reported:
            return  # Only report the same message once.
        self._report_inconsistency.reported.add(message)
        if lineno is None:
            print(f'{file}: {msg % args}')
        else:
            print(f'{file}, line {lineno}: {msg % args}')

    def _parse_vrt(self, file: Path, line_count: int, token_count: int, callback: CorpusHandler) -> int:
        open_spans: list[str] = []
        open_span_data: list[tuple[int, dict[str, bytes]]] = []

        lineno = 0
        expected_column_count = len(self.columns)
        try:
            with file.open('r') as f:
                lines = progress(f, file.name, unit=' lines', unit_scale=True, total=line_count)
                for lineno, content in enumerate(lines, start=1):
                    if content.isspace():
                        continue

                    closing_bracket = content.rfind('>')
                    if content.startswith('<') and closing_bracket >= 0:
                        match content[1]:
                            case '!':  # <!-- xml comment -->
                                continue
                            case '?':  # <?xml processing instruction>
                                continue

                            case '/':  # </SPAN>
                                span_name = content[2:closing_bracket].strip()
                                if open_spans[-1] != span_name:
                                    continue  # End of a region not indexed.

                                open_spans.pop()
                                start, attributes = open_span_data.pop()
                                if start == token_count:
                                    self._report_inconsistency(
                                        file,
                                        lineno,
                                        'Empty region %s. Empty regions are skipped.',
                                        span_name,
                                    )
                                    continue  # Empty regions have no representable token range.

                                if span_name in open_spans:
                                    self._report_inconsistency(
                                        file,
                                        lineno,
                                        'End of nested region %s. Nested regions are skipped.',
                                        span_name,
                                    )
                                    continue

                                extracted_attributes = {
                                    key: attributes.get(key, VrtParser.NO_VALUE)
                                    for key in self.spans[span_name]
                                }
                                callback.on_span(span_name, start, token_count, extracted_attributes)

                            case _:
                                span_name, attributes = extract_opening_tag(content)

                                if span_name in self.spans:
                                    open_spans.append(span_name)
                                    open_span_data.append((token_count, attributes))

                    else:
                        column_values = html.unescape(content.rstrip('\n\r')).split('\t')
                        if len(column_values) != expected_column_count:
                            self._report_inconsistency(
                                file,
                                lineno,
                                'Fewer columns than expected. Some values will be undefined for token %d',
                                token_count,
                            )
                            column_values += [''] * (expected_column_count - len(column_values))

                        attributes = {
                            column: value.encode()
                            for column, value in zip(self.columns, column_values)
                        }
                        callback.on_token(token_count, attributes)
                        token_count += 1
        except Exception as e:
            raise ValueError(f'{file}, line {lineno}: {e}') from e
        return token_count
