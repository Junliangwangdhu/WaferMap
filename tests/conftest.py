"""
Shared pytest fixtures for the wafermap testing suite.

This module provides common fixtures used across unit and integration tests
for the MixedWM38 wafer defect pattern recognition project.
"""

import pytest
import numpy as np
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, patch
# tensorflow import commented out for testing setup - uncomment when tensorflow is available
# import tensorflow as tf


@pytest.fixture(scope="session")
def temp_dir():
    """Create a temporary directory for test files."""
    temp_dir = tempfile.mkdtemp()
    yield Path(temp_dir)
    shutil.rmtree(temp_dir)


@pytest.fixture
def sample_wafer_data():
    """Generate sample wafer map data for testing."""
    # Create a 52x52 wafer map with some defect patterns
    wafer_map = np.zeros((52, 52), dtype=int)
    # Add some normal dies (value 1)
    wafer_map[10:42, 10:42] = 1
    # Add some defective dies (value 2) 
    wafer_map[20:25, 20:25] = 2
    wafer_map[30:35, 15:20] = 2
    return wafer_map


@pytest.fixture
def sample_defect_labels():
    """Generate sample defect labels using one-hot encoding."""
    # 8-dimensional one-hot encoding for defect types C2-C9
    labels = np.array([1, 0, 1, 0, 0, 1, 0, 0], dtype=int)  # Mixed defect example
    return labels


@pytest.fixture
def sample_dataset():
    """Generate a small sample dataset for testing."""
    n_samples = 10
    wafer_maps = []
    labels = []
    
    for i in range(n_samples):
        # Create varied wafer maps
        wafer_map = np.random.choice([0, 1, 2], size=(52, 52), p=[0.1, 0.8, 0.1])
        wafer_maps.append(wafer_map)
        
        # Create random one-hot labels
        label = np.zeros(8)
        label[np.random.choice(8, size=np.random.randint(1, 4), replace=False)] = 1
        labels.append(label)
    
    return np.array(wafer_maps), np.array(labels)


@pytest.fixture
def mock_tensorflow_model():
    """Mock TensorFlow model for testing."""
    model = Mock()
    model.predict.return_value = np.random.random((1, 8))
    model.evaluate.return_value = [0.5, 0.85]  # [loss, accuracy]
    model.fit.return_value = Mock()
    return model


@pytest.fixture
def mock_model_config():
    """Mock model configuration for testing."""
    return {
        'input_shape': (52, 52, 1),
        'num_classes': 8,
        'learning_rate': 0.001,
        'batch_size': 32,
        'epochs': 10
    }


@pytest.fixture
def numpy_random_seed():
    """Set numpy random seed for reproducible tests."""
    np.random.seed(42)
    yield
    # Reset random state after test
    np.random.seed(None)


@pytest.fixture
def tensorflow_random_seed():
    """Set TensorFlow random seed for reproducible tests."""
    # tf.random.set_seed(42)  # Uncomment when tensorflow is available
    yield
    # TensorFlow doesn't have a reset function, seed will persist


@pytest.fixture
def sample_training_data():
    """Generate sample training data with proper shapes."""
    batch_size = 16
    x_train = np.random.random((batch_size, 52, 52, 1)).astype(np.float32)
    y_train = np.random.randint(0, 2, (batch_size, 8)).astype(np.float32)
    return x_train, y_train


@pytest.fixture
def mock_file_paths(temp_dir):
    """Create mock file paths for testing file I/O operations."""
    paths = {
        'data_file': temp_dir / "test_data.npz",
        'model_file': temp_dir / "test_model.h5",
        'config_file': temp_dir / "test_config.json",
        'output_dir': temp_dir / "outputs"
    }
    paths['output_dir'].mkdir(exist_ok=True)
    return paths


@pytest.fixture
def suppress_tensorflow_warnings():
    """Suppress TensorFlow warnings during testing."""
    import os
    old_level = os.environ.get('TF_CPP_MIN_LOG_LEVEL', '0')
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress INFO and WARNING
    yield
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = old_level


@pytest.fixture(autouse=True)
def clean_tensorflow_session():
    """Clean TensorFlow session after each test."""
    yield
    # Clear any existing TensorFlow sessions
    # tf.keras.backend.clear_session()  # Uncomment when tensorflow is available