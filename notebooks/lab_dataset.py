import os
import numpy as np
from torch.utils.data import Dataset

class Datos_LAB_GFN(Dataset):
    """
    Dataset for Time-of-Flight (TOF) measurements acquired by the Nuclear Physics Group at UCM (Spain).
    Encapsulates loading and processing logic for experimental data acquired at different detector positions.
    """

    def __init__(self, data_dir):
        """
        Initialize the dataset with configuration and placeholders.

        Parameters:
        - data_dir (str): Path to the directory containing the dataset files.
        """
        self.time_step = 0.2  # Sampling time step in ns
        self.positions = np.array([-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5])  # Discrete position indices
        self.step_size = 0.066  # Conversion factor: 1 cm → 0.066 ns TOF difference
        self.Theoretical_TOF = self.step_size * self.positions  # Theoretical TOF shifts in ns based on positions
        self.data_dir = data_dir  # Directory with .npz data files

    def load(self, split = 'test'):
        """
        Data of every position, concatenated in position order: the files Na22_norm_pos{i}_{split}.npz
        (pos_min_{|i|} for negative positions). split: 'test' or 'val_FS'.

        Raises ValueError if no file could be loaded from data_dir.
        """
        data = []
        for i in self.positions:
            filename = f"Na22_norm_pos{i}_{split}.npz" if i >= 0 else f"Na22_norm_pos_min_{abs(i)}_{split}.npz"
            filepath = os.path.join(self.data_dir, filename)
            if os.path.exists(filepath):
                data.append(np.load(filepath, mmap_mode="r")["data"])
            else:
                print(f"Warning: {filepath} not found.")
        if not data:
            raise ValueError("No valid data files found!")
        self.data = np.concatenate(data, axis=0)
        return self.data

    def load_test_data(self):
        """Test data of every position (load('test'))."""
        return self.load('test')

    def load_FS_data(self):
        """Full-statistics validation data of every position (load('val_FS'))."""
        return self.load('val_FS')

    def load_params(self):
        """
        Return the time step and detector positions used in this dataset.

        Returns:
        - tuple: (time_step, positions)
        """
        return self.time_step, self.positions, self.Theoretical_TOF

    def get_TOF_slices_eval(self, TOF):
        """
        Slice the evaluation TOF array into segments by position.

        Parameters:
        - TOF (np.ndarray): Input TOF array.

        Returns:
        - dict: Mapping of position index to corresponding TOF slices.

        Raises:
        - ValueError: If TOF is None.
        """
        if TOF is None:
            raise ValueError("TOF array cannot be None.")

        size = int(TOF.shape[0] / self.Theoretical_TOF.shape[0])
        return {
            position: TOF[(position + np.max(self.positions)) * size : (position + np.max(self.positions) + 1) * size]
            for position in self.positions
        }
