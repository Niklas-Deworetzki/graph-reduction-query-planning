import json
import os
from abc import ABC, abstractmethod
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Generator, Iterable, Literal, Optional, Self, override

from pyroaring import BitMap

from grqe.corpus.build_index import build_binary_index, build_unary_index
from grqe.corpus.disk import IntArray, SymbolCollection
from grqe.corpus.frequencies import Frequencies, build_frequency_file
from grqe.corpus.index import BinaryIndex, Index, UnaryIndex
from grqe.type_definitions import BinarySignature, Feature, IndexSignature, Symbol, UnarySignature
from grqe.util import transaction

CORPUS_DIR = Path(os.path.abspath(os.getcwd()))


class Corpus:
    name: str
    base: CorpusDir

    def __init__(self, name: str, corpora_dir: Path = None):
        self.name = name

        root = (corpora_dir if corpora_dir is not None else CORPUS_DIR) / name
        self.base = CorpusDir(self, root)

    @contextmanager
    def lock(self) -> Generator[Self]:
        # TODO: Actually implement some locking logic
        try:
            self.base.acquire()
            yield self
        finally:
            self.base.release()

    def decode(self, positions: Iterable[int], features: Iterable[Feature]) -> dict[Feature, list[bytes]]:
        decoders: list[tuple[AnnotationsDir, list[bytes]]] = []
        result = {}

        for feature in features:
            decoded = []
            result[feature] = decoded

            feature_track = self.base.tokens.annotation(feature)
            decoders.append((feature_track, decoded))

        for position in positions:
            for annotation, decoded in decoders:
                decoded.append(annotation.value_at(position))
        return result

    def get_symbol(self, feature: Feature, value: bytes) -> Symbol:
        return self.base.tokens.annotation(feature).to_symbol(value)

    def features(self) -> set[str]:
        return set(self.tokens().keys())

    def feature(self, name: str) -> AnnotationsDir:
        return self.base.tokens.annotation(name)

    def tokens(self) -> dict[str, AnnotationsDir]:
        return self.base.tokens.annotations()

    def spans(self) -> dict[str, SpanDir]:
        return self.base.spans.spans()

    def span(self, name: str) -> SpanDir:
        return self.spans()[name]

    def unary_indexes(self) -> dict[UnarySignature, UnaryIndex]:
        return {
            UnarySignature(feature): annotation.index
            for feature, annotation in self.base.tokens.annotations().items()
            if annotation.index
        }

    def unary_index(self, feature: str) -> Optional[UnaryIndex]:
        signature = UnarySignature(feature)
        return self.unary_indexes().get(signature)

    def binary_indexes(self) -> dict[BinarySignature, BinaryIndex]:
        return self.base.indexes.binary_indexes

    def binary_index(self, feature1: str, distance: int, feature2: str) -> Optional[BinaryIndex]:
        signature = BinarySignature(feature1, distance, feature2)
        return self.binary_indexes().get(signature)

    def __len__(self):
        return self.base.tokens.count


class DirNode(ABC):
    """Abstract base class for entities backed by the file system."""

    path: Path

    def __init__(self, path: Path):
        """Creates the directory with the given name."""
        self.path = path
        self.ensure()

    def ensure(self):
        self.path.mkdir(parents=True, exist_ok=True)

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *_):
        self.release()

    @abstractmethod
    def acquire(self):
        ...

    @abstractmethod
    def release(self):
        ...

    def load_metadata(self, path: Path = None) -> dict:
        """Attempts to load 'metadata.json' in this directory, if present."""
        try:
            with open((path or self.path) / 'metadata.json', 'r') as f:
                return json.load(f)
        except FileNotFoundError, json.JSONDecodeError:
            return {}

    def save_metadata(self, **kwargs):
        """Saves the given parameters to 'metadata.json' in this directory."""
        with open(self.path / 'metadata.json', 'w') as f:
            json.dump(kwargs, f)


class CorpusDir(DirNode):
    """Directory structure for an entire corpus, holding tokens, spans and indexes."""
    tokens: TokensDir
    spans: SpansDir
    indexes: IndexDir

    default_span: Optional[str]
    default_attribute: Optional[str]

    def __init__(self, corpus: Corpus, base_dir: Path):
        super().__init__(base_dir)
        self.tokens = TokensDir(self.path / 'tokens')
        self.spans = SpansDir(self.path / 'spans')
        self.indexes = IndexDir(corpus, self.path / 'indexes')

        self._update_from_metadata()

    def _update_from_metadata(self):
        metadata = self.load_metadata()
        self.default_span = metadata.get('default_span')
        self.default_attribute = metadata.get('default_attribute')

    @override
    def acquire(self):
        self.tokens.acquire()
        self.spans.acquire()
        self.indexes.acquire()

        self._update_from_metadata()

    @override
    def release(self):
        self.tokens.release()
        self.spans.release()
        self.indexes.release()

    def persist_defaults(self, default_span: Optional[str] = None, default_attribute: Optional[str] = None):
        metadata = self.load_metadata()
        self.default_span = default_span or metadata.get('default_span')
        self.default_attribute = default_attribute or metadata.get('default_attribute')

        self.save_metadata(default_span=default_span, default_attribute=default_attribute)


class AnnotationsDir(DirNode):
    """Directory structure for one track of annotations. Contains the encoded SymbolCollection
    and the symbols at each position.

    Both are available after calling load."""
    symbols_path: Path
    values_path: Path
    index_path: Path
    frequencies_path: Path

    symbols: SymbolCollection
    values: IntArray
    index: Optional[UnaryIndex]
    frequencies: Optional[Frequencies]

    count: int

    def __init__(self, path: Path, count: int):
        super().__init__(path)
        self.symbols_path = self.path / 'symbols'
        self.values_path = self.path / 'values'
        self.index_path = self.path / 'index'
        self.frequencies_path = self.path / 'frequencies'

        self.count = count
        self.symbols = None
        self.values = None
        self.index = None
        self.frequencies = None

    @override
    def acquire(self):
        """Load the symbols and values for this annotation."""
        self.symbols = SymbolCollection(self.symbols_path)
        self.values = IntArray(self.values_path)
        with suppress(FileNotFoundError):
            self.index = UnaryIndex(self.index_path, self.values)
        with suppress(FileNotFoundError):
            self.frequencies = Frequencies(self.frequencies_path)

    @override
    def release(self):
        """Release the symbols and values for this annotation."""
        self.symbols.close()
        self.values.close()
        self.symbols = None
        self.values = None

        if self.index:
            self.index.close()
            self.index = None

    def to_symbol(self, value: bytes) -> Symbol | Literal[-1]:
        return self.symbols.to_symbol(value)

    def from_symbol(self, symbol: Symbol) -> bytes:
        return self.symbols.from_symbol(symbol)

    def value_at(self, position: int) -> bytes:
        return self.from_symbol(self.values[position])

    def write_symbols(self, values: set[bytes]):
        SymbolCollection.build(self.symbols_path, values)

    def prepare_write_values(self):
        self.symbols = SymbolCollection(self.symbols_path)
        self.values = IntArray.create(
            self.count, self.values_path, max_value=len(self.symbols)
        )

    def create_index(self, force: bool = False, include_frequencies: bool = True):
        if self.index_path.exists() and not force:
            return

        if self.path.parent.name != 'tokens':
            description = f'{self.path.parent.name}.{self.path.name}'
        else:
            description = self.path.name

        frequencies_path = self.frequencies_path if include_frequencies else None
        with transaction(self.index_path):
            build_unary_index(description, self.index_path, self.values, frequencies_path)

    def create_frequencies(self, force: bool = False):
        if self.frequencies_path.exists() and not force:
            return

        with transaction(self.frequencies_path):
            build_frequency_file(self.frequencies_path, self.values)


class TokensDir(DirNode):
    """Manages all token-level annotations."""
    count: int

    managed_annotations: dict[str, AnnotationsDir]

    def __init__(self, path: Path):
        super().__init__(path)
        self.count = self.load_metadata().get('count', 0)

        self.managed_annotations = {
            p.name: AnnotationsDir(p, self.count)
            for p in self.path.iterdir()
            if p.is_dir()
        }

    def persist_token_count(self, count: int):
        self.count = count
        self.save_metadata(count=count)

    @override
    def acquire(self):
        for annotation in self.managed_annotations.values(): annotation.acquire()

    @override
    def release(self):
        for annotation in self.managed_annotations.values(): annotation.release()

    def annotations(self) -> dict[str, AnnotationsDir]:
        return self.managed_annotations

    def annotation(self, name: str) -> AnnotationsDir:
        if name not in self.managed_annotations:
            result = AnnotationsDir(self.path / name, self.count)
            self.managed_annotations[name] = result
            return result
        return self.managed_annotations[name]


class SpanDir(DirNode):
    """One encoded span. Has metadata attached and annotations as children."""
    insides_path: Path
    beginnings_path: Path
    ends_path: Path

    insides: BitMap
    beginnings: BitMap
    ends: BitMap

    count: int
    managed_annotations: dict[str, AnnotationsDir]

    def __init__(self, path: Path):
        super().__init__(path)
        self.insides_path = self.path / 'i.bin'
        self.beginnings_path = self.path / 'b.bin'
        self.ends_path = self.path / 'e.bin'

        self.count = self.load_metadata().get('count')
        self.managed_annotations = {
            p.name: AnnotationsDir(p, self.count)
            for p in self.path.iterdir()
            if p.is_dir()
        }

    @override
    def acquire(self):
        self.beginnings = SpanDir._read_bitmap(self.beginnings_path)
        self.ends = SpanDir._read_bitmap(self.ends_path)
        self.insides = SpanDir._read_bitmap(self.insides_path)

        for annotation in self.managed_annotations.values(): annotation.acquire()

    @override
    def release(self):
        for annotation in self.managed_annotations.values(): annotation.release()

        del self.beginnings
        del self.ends
        del self.insides

    def persist_ranges(self, beginnings: BitMap, ends: BitMap):
        self.beginnings = BitMap(beginnings)
        self.ends = BitMap(ends)

        insides = BitMap()
        count = 0
        for first, last in zip(self.beginnings, self.ends):
            insides.add_range(first, last)
            count += 1
        self.insides = insides
        self.count = count

        SpanDir._write_bitmap(self.beginnings_path, self.beginnings)
        SpanDir._write_bitmap(self.ends_path, self.ends)
        SpanDir._write_bitmap(self.insides_path, self.insides)

        self.save_metadata(count=self.count)

    @staticmethod
    def _write_bitmap(path: Path, bitmap: BitMap):
        with path.open('wb') as f: f.write(bitmap.serialize())

    @staticmethod
    def _read_bitmap(path: Path) -> BitMap:
        with path.open('rb') as f: return BitMap.deserialize(f.read())

    def annotations(self) -> dict[str, AnnotationsDir]:
        return self.managed_annotations

    def annotation(self, name: str) -> AnnotationsDir:
        if name not in self.managed_annotations:
            result = AnnotationsDir(self.path / name, self.count)
            self.managed_annotations[name] = result
            return result
        return self.managed_annotations[name]


class SpansDir(DirNode):
    """Manages all encoded spans."""

    managed_spans: dict[str, SpanDir]

    def __init__(self, path):
        super().__init__(path)
        self.managed_spans = {
            p.name: SpanDir(p)
            for p in self.path.iterdir()
            if p.is_dir()
        }

    @override
    def acquire(self):
        for span in self.managed_spans.values(): span.acquire()

    @override
    def release(self):
        for span in self.managed_spans.values(): span.release()

    def spans(self) -> dict[str, SpanDir]:
        return self.managed_spans

    def span(self, name: str) -> SpanDir:
        if name not in self.managed_spans:
            result = SpanDir(self.path / name)
            self.managed_spans[name] = result
            return result
        return self.managed_spans[name]


class IndexDir(DirNode):
    corpus: Corpus
    binary_indexes: dict[BinarySignature, BinaryIndex]

    def __init__(self, corpus: Corpus, path: Path):
        super().__init__(path)
        self.corpus = corpus
        self.unary_indexes = {}
        self.binary_indexes = {}

    @staticmethod
    def filename(signature: IndexSignature) -> str:
        return str(signature)

    @override
    def acquire(self):
        for p in self.path.iterdir():
            if not p.is_dir():
                continue
            else:
                signature = IndexSignature.parse(p.name)
                if isinstance(signature, BinarySignature):
                    feature1 = self.corpus.tokens()[signature.feature1].values
                    feature2 = self.corpus.tokens()[signature.feature2].values
                    self.binary_indexes[signature] = BinaryIndex(p, feature1, signature.distance, feature2)

    @override
    def release(self):
        for index in self.binary_indexes.values(): index.close()

    def unary(self, feature: str) -> UnaryIndex:
        return self.corpus.base.tokens.annotation(feature).index

    def _lookup[S: IndexSignature, I: Index](self, signature: S, ctor: type[I], cache: dict[S, I]) -> I:
        if signature not in cache:
            path = self.path / self.filename(signature)
            path.mkdir(parents=True, exist_ok=True)
            cache[signature] = ctor(self.corpus, path, signature)
        return cache[signature]

    def binary(self, feature1: str, distance: int, feature2: str) -> BinaryIndex:
        signature = BinarySignature(feature1, distance, feature2)
        return self._lookup(signature, BinaryIndex, self.binary_indexes)

    def create_index(self, signature: IndexSignature, force: bool = False, min_frequency: int = None):
        if isinstance(signature, UnarySignature):
            self.corpus.base.tokens.annotation(signature.feature).create_index(force=force)

        elif isinstance(signature, BinarySignature):
            index_path = self.path / self.filename(signature)

            if index_path.exists() and not force:
                return

            feature1 = self.corpus.tokens()[signature.feature1]
            feature2 = self.corpus.tokens()[signature.feature2]
            with transaction(index_path):
                build_binary_index(
                    str(signature), index_path,
                    feature1.index, feature1.frequencies,
                    signature.distance,
                    feature2.index, feature2.frequencies,
                    min_frequency
                )
