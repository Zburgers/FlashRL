import pytest
import torch
from playwright.async_api import Error

from flashrl.envs.chrome import ChromeDino

# Tiny networks lose far more to thread switching than they gain from more cores.
torch.set_num_threads(1)


@pytest.fixture(scope="session")
def chrome():
    try:
        browser = ChromeDino(2)
    except Error as error:
        if "is not found" not in str(error):
            raise
        pytest.skip("Google Chrome is not installed")
    with browser:
        yield browser
