"""pytest configuration."""

import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: marks tests as slow (VECT-GAN training, etc.)")
