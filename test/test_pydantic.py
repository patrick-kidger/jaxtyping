import dataclasses

import numpy as np
import pytest

from jaxtyping import Float, jaxtyped, TypeCheckError


pydantic = pytest.importorskip("pydantic")


def test_pydantic_function():
    typechecker = pydantic.validate_call(
        config=pydantic.ConfigDict(arbitrary_types_allowed=True),
        validate_return=True,
    )

    @jaxtyped(typechecker=typechecker)
    def batch_outer_product(
        x: Float[np.ndarray, "b c1"], y: Float[np.ndarray, "b c2"]
    ) -> Float[np.ndarray, "b c1 c2"]:
        return x[:, :, None] * y[:, None, :]

    x = np.ones((5, 3))
    y = np.ones((5, 12))
    result = batch_outer_product(x, y)
    assert result.shape == (5, 3, 12)

    with pytest.raises(TypeCheckError, match="parameter 'y'"):
        batch_outer_product(np.ones((5, 3)), np.ones((12, 5)))

    @jaxtyped(typechecker=typechecker)
    def bad_return(x: Float[np.ndarray, "b c"]) -> Float[np.ndarray, "b c"]:
        return np.ones((2, 99))

    with pytest.raises(TypeCheckError, match="checking the return value"):
        bad_return(np.ones((2, 3)))


def test_pydantic_dataclass():
    typechecker = pydantic.validate_call(
        config=pydantic.ConfigDict(arbitrary_types_allowed=True),
        validate_return=True,
    )

    @jaxtyped(typechecker=typechecker)
    @dataclasses.dataclass
    class MyDataclass:
        x: Float[np.ndarray, "b c"]

    dc = MyDataclass(np.ones((2, 3)))
    assert dc.x.shape == (2, 3)

    with pytest.raises(TypeCheckError, match="parameter 'x'"):
        MyDataclass(np.ones((2,)))
