import os
import pandas as pd
import numpy as np
from dimension import Dimension

class DataLoader:
    def __init__(self, data_dir, csv_path, units_csv_path):
        """
        Initializes the DataLoader for the AI Feynman dataset.
        
        Args:
            data_dir (str): Path to the directory containing equation text files.
            csv_path (str): Path to the FeynmanEquations.csv metadata file.
            units_csv_path (str): Path to the units.csv containing physics dimensions.
        """
        self.data_dir = data_dir
        self.metadata = pd.read_csv(csv_path)
        self.units_df = pd.read_csv(units_csv_path)
        self.units_dict = self._parse_units()
        
    def _parse_units(self):
        """
        Parse units.csv which uses a [m, s, kg, T, V] basis and convert it 
        into the 7 SI base units [kg, m, s, K, A, mol, cd] as required.
        """
        units_dict = {}
        for _, row in self.units_df.iterrows():
            var_name = row['Variable']
            if pd.isna(var_name):
                continue
                
            m = float(row['m']) if not pd.isna(row['m']) else 0.0
            s = float(row['s']) if not pd.isna(row['s']) else 0.0
            kg = float(row['kg']) if not pd.isna(row['kg']) else 0.0
            T = float(row['T']) if not pd.isna(row['T']) else 0.0
            V = float(row['V']) if not pd.isna(row['V']) else 0.0
            
            # Convert [m, s, kg, T, V] to [kg, m, s, K, A, mol, cd]
            # V = Voltage = J / C = (kg * m^2 / s^2) / (A * s) = kg * m^2 * s^-3 * A^-1
            # Therefore, an exponent of V contributes to kg, m, s, and A directly.
            vector_7 = np.zeros(7)
            vector_7[0] = kg + V * 1       # kg
            vector_7[1] = m + V * 2        # m
            vector_7[2] = s + V * -3       # s
            vector_7[3] = T                # K (Temperature)
            vector_7[4] = V * -1           # A (Current)
            vector_7[5] = 0.0              # mol
            vector_7[6] = 0.0              # cd
            
            units_dict[var_name] = Dimension(vector_7)
            
        return units_dict
            
    def get_dimension(self, variable_name):
        """
        Get the 7 SI dimension vector for a variable.
        If not found, returns Dimensionless.
        """
        return self.units_dict.get(variable_name, Dimension.dimensionless())

    def load_equation(self, filename):
        """
        Load features and target for a physics equation.
        
        Args:
            filename (str): Name of the text file inside data_dir (e.g. "I.10.7")
            
        Returns:
            X (np.ndarray): Shape (N, num_features).
            y (np.ndarray): Shape (N,).
            variables (list of dict): List of variable metadata (name, dimension).
            target_variable (dict): Target variable metadata (name, dimension).
            formula (str): The true formula string.
        """
        file_path = os.path.join(self.data_dir, filename)
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File {file_path} not found")
            
        data = np.loadtxt(file_path)
        
        # Metadata extraction
        row_matches = self.metadata[self.metadata['Filename'] == filename]
        if len(row_matches) == 0:
            raise ValueError(f"No metadata found for equation {filename}")
        
        row = row_matches.iloc[0]
        n_vars = int(row['# variables'])
        
        # In Feynman data, first n columns are inputs, n+1 is output
        # Assuming the generated benchmark text files follow this structure
        if len(data.shape) > 1 and data.shape[1] >= (n_vars + 1):
            X = data[:, :n_vars]
            y = data[:, n_vars]
        else:
            raise ValueError(f"Data format error in {filename}: less columns than expected.")
        
        # Parse variables
        variables = []
        for i in range(1, n_vars + 1):
            var_name = row[f'v{i}_name']
            var_dim = self.get_dimension(var_name)
            variables.append({'name': var_name, 'dimension': var_dim})
            
        target_name = row['Output']
        target_dim = self.get_dimension(target_name)
        target_variable = {'name': target_name, 'dimension': target_dim}
        
        return X, y, variables, target_variable, row['Formula']
