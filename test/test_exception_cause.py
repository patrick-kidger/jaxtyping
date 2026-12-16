import functools as ft
import gc
import inspect
from typing import Any

import numpy as np
import pytest

from jaxtyping import config, Float, Int, jaxtyped, TypeCheckError
from jaxtyping._typeguard import typechecked


def test_parameter_error_cause_is_underlying_exception():
    @jaxtyped(typechecker=typechecked)
    def f(x: dict[str, Int[np.ndarray, ""] | None]):
        pass

    with pytest.raises(TypeCheckError) as exc_info:
        f({"a": 0})

    err = exc_info.value
    assert "The problem arose whilst typechecking parameter 'x'." in str(err)
    assert type(err.__cause__) is TypeError
    assert "got int instead" in str(err.__cause__)


def test_shape_mismatch_cause_is_underlying_exception():
    @jaxtyped(typechecker=typechecked)
    def f(x: Float[np.ndarray, "a b"], y: Float[np.ndarray, "a b"]):
        pass

    with pytest.raises(TypeCheckError) as exc_info:
        f(np.zeros((2, 3), dtype=np.float32), np.zeros((3, 3), dtype=np.float32))

    err = exc_info.value
    assert "The problem arose whilst typechecking parameter 'y'." in str(err)
    assert type(err.__cause__) is TypeError


def test_unlocalized_parameter_error_preserves_cause():
    def joint_typechecker(fn):
        sig = inspect.signature(fn)
        annotated_count = sum(
            1
            for p in sig.parameters.values()
            if p.annotation not in (inspect.Parameter.empty, Any)
        )

        @ft.wraps(fn)
        def wrapper(*args, **kwargs):
            if annotated_count >= 2:
                raise TypeError("joint constraint failed")
            return fn(*args, **kwargs)

        return wrapper

    @jaxtyped(typechecker=joint_typechecker)
    def f(x: int, y: int):
        pass

    with pytest.raises(TypeCheckError) as exc_info:
        f(1, 2)

    err = exc_info.value
    assert type(err.__cause__) is TypeError
    assert str(err.__cause__) == "joint constraint failed"


def test_remove_typechecker_stack_sets_cause_none():
    @jaxtyped(typechecker=typechecked)
    def f(x: int):
        pass

    prev = config.jaxtyping_remove_typechecker_stack
    config.update("jaxtyping_remove_typechecker_stack", True)
    try:
        with pytest.raises(TypeCheckError) as exc_info:
            f("not-an-int")
        assert exc_info.value.__cause__ is None
    finally:
        config.update("jaxtyping_remove_typechecker_stack", prev)


def test_single_arg_cause_has_no_duplicate_context():
    def simple_typechecker(fn):
        @ft.wraps(fn)
        def wrapper(*args, **kwargs):
            raise ValueError("bad arg")

        return wrapper

    @jaxtyped(typechecker=simple_typechecker)
    def f(x: int):
        pass

    with pytest.raises(TypeCheckError) as exc_info:
        f("bad")

    err = exc_info.value
    assert type(err.__cause__) is ValueError
    assert str(err.__cause__) == "bad arg"
    assert err.__cause__.__context__ is None


def test_parameter_error_no_reference_cycle():
    def failing_typechecker(fn):
        @ft.wraps(fn)
        def wrapper(*args, **kwargs):
            raise ValueError("bad arg")

        return wrapper

    @jaxtyped(typechecker=failing_typechecker)
    def f(x: int):
        pass

    try:
        gc.disable()
        gc.collect()
        gc.collect()
        gc.garbage.clear()

        try:
            f("bad")
        except TypeCheckError:
            pass

        gc.set_debug(gc.DEBUG_SAVEALL)
        gc.collect()
        assert not gc.garbage
    finally:
        gc.set_debug(0)
        gc.garbage.clear()
        gc.collect()
        gc.enable()
