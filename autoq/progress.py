from typing import Iterable, Iterator, Optional, TypeVar


T = TypeVar("T")


try:
    from tqdm.auto import tqdm as _tqdm
except ImportError:  # pragma: no cover - optional dependency
    _tqdm = None


class _NoOpTqdm:
    def __init__(self, iterable: Optional[Iterable[T]] = None, total: Optional[int] = None, **_: object):
        self.iterable = iterable
        self.total = total

    def __iter__(self) -> Iterator[T]:
        if self.iterable is None:
            return iter(())
        return iter(self.iterable)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False

    def update(self, n: int = 1) -> None:
        return None

    def set_postfix(self, ordered_dict=None, refresh: bool = True, **kwargs: object) -> None:
        return None

    def set_description(self, desc: Optional[str] = None, refresh: bool = True) -> None:
        return None

    def close(self) -> None:
        return None


def tqdm(iterable: Optional[Iterable[T]] = None, **kwargs: object):
    defaults = {
        "dynamic_ncols": True,
        "smoothing": 0.05,
    }
    defaults.update(kwargs)
    if _tqdm is None:
        return _NoOpTqdm(iterable=iterable, total=defaults.get("total"))
    return _tqdm(iterable, **defaults)
