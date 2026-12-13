import pytest

from src.config import GeneratorConfig, LLMConfig
from src.generator import SyntheticDataGenerator


@pytest.fixture
def mock_gen_config() -> GeneratorConfig:
    return GeneratorConfig(llm=LLMConfig(provider="mock", model="strong"), samples_per_task=4)


@pytest.fixture
def samples(mock_gen_config):
    return SyntheticDataGenerator(mock_gen_config).generate(samples_per_task=4)
