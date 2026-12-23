from src.utils import get_logger, load_config, set_seed


def test_seed():
    # Verify set_seed runs without error
    set_seed(42)


def test_config():
    # Verify base config loads expected keys
    cfg = load_config("configs/base.yaml")
    assert "paths" in cfg
    assert cfg["split"]["seed"] == 42


def test_logger():
    # Verify logger initialization
    logger = get_logger("test")
    assert logger.name == "test"
