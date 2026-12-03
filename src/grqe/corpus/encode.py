from dataclasses import dataclass
import sys
from functools import lru_cache
from pathlib import Path
from typing import Optional

from pyroaring import BitMap

from grqe.corpus.corpus import AnnotationsDir, CorpusDir
from grqe.corpus.parser import CorpusHandler, VrtParser

class AnnotationCollector:
    column_data: dict[str, set[bytes]]
    span_beginnings: dict[str, BitMap]
    span_ends: dict[str, BitMap]
    span_data: dict[str, dict[str, set[bytes]]]

    def __init__(self, columns: list[str], spans: dict[str, set[str]]):
        self.column_data = {column: set() for column in columns}

        self.span_beginnings = {}
        self.span_ends = {}
        self.span_data = {}
        for span, keys in spans.items():
            self.span_beginnings[span] = BitMap()
            self.span_ends[span] = BitMap()
            self.span_data[span] = {key: set() for key in keys}

    def on_token(self, position: int, attributes: dict[str, bytes]):
        for key, collector in self.column_data.items():
            collector.add(attributes[key])

    def on_span(self, span: str, begin: int, end: int, attributes: dict[str, bytes]):
        self.span_beginnings[span].add(begin)
        self.span_ends[span].add(end)

        for key, collector in self.span_data[span].items():
            collector.add(attributes[key])

class CachedAnnotationsWriter:
    base: AnnotationsDir

    def __init__(self, base: AnnotationsDir):
        self.base = base
        self.cached_lookup = lru_cache(maxsize=1024 * 8)(self.base.to_symbol)


    def write_value(self, offset: int, value: bytes):
        encoded_value = self.cached_lookup(value)
        self.base.values[offset] = encoded_value


@dataclass
class MutableInt:
    value: int = 0

class AnnotationEncoder:
    column_data: dict[str, CachedAnnotationsWriter]
    span_data: dict[str, dict[str, CachedAnnotationsWriter]]
    span_count: dict[str, MutableInt]

    def __init__(self, corpus: CorpusDir, columns: list[str], spans: dict[str, set[str]]):
        self.column_data = {column: CachedAnnotationsWriter(corpus.tokens.annotation(column)) for column in columns}

        self.span_data = {}
        self.span_count = {}
        for span, keys in spans.items():
            span_dir = corpus.spans.span(span)
            self.span_data[span] = {key: CachedAnnotationsWriter(span_dir.annotation(key)) for key in keys}
            self.span_count[span] = MutableInt()

        for annotation_dir in self.column_data.values():
            annotation_dir.base.prepare_write_values()

        for annotations in self.span_data.values():
            for annotation_dir in annotations.values():
                annotation_dir.base.prepare_write_values()

    def on_token(self, position: int, attributes: dict[str, bytes]):
        for key, annotations_dir in self.column_data.items():
            annotations_dir.write_value(position, attributes[key])

    def on_span(self, span: str, begin: int, end: int, attributes: dict[str, bytes]):
        count = self.span_count[span]

        for key, annotations_dir in self.span_data[span].items():
            annotations_dir.write_value(count.value, attributes[key])

        count.value += 1

def encode_corpus(
        corpus: CorpusDir,
        columns: list[str],
        spans: Optional[dict[str, set[str]]],
        sources: list[Path],
):
    print('(1/3) Preparing files...', file=sys.stderr)
    parser = VrtParser(columns)
    spans = parser.prepare(sources, spans)

    print('(2/3) Collecting symbols...', file=sys.stderr)
    collector = AnnotationCollector(columns, spans)
    token_count = parser.process(CorpusHandler(collector.on_token, collector.on_span))

    corpus.tokens.persist_token_count(token_count)
    for column in columns:
        corpus.tokens.annotation(column).write_symbols(
            collector.column_data[column]
        )

    for span, span_annotations in list(spans.items()):
        if len(collector.span_beginnings[span]) == 0:
            # Only empty instances of span present in source files which are skipped when encoding.
            # We can therefore ignore this span and remove it from further processing.
            del spans[span]
            continue

        span_dir = corpus.spans.span(span)

        span_dir.persist_ranges(collector.span_beginnings[span], collector.span_ends[span])
        for span_annotation in span_annotations:
            span_dir.annotation(span_annotation).write_symbols(
                collector.span_data[span][span_annotation]
            )
    del collector

    print('(3/3) Encoding data...', file=sys.stderr)
    encoder = AnnotationEncoder(corpus, columns, spans)
    parser.process(CorpusHandler(encoder.on_token, encoder.on_span))
    del encoder
