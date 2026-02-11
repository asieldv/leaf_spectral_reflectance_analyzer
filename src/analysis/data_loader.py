import os
import glob
import pandas as pd
import re

class DataLoader:
    def __init__(self, root_dir: str):
        self.root_dir = root_dir
        self.treatment_map = {
            '4': {'Humidity': 'High', 'Group': 'Crop'},
            '2': {'Humidity': 'Medium', 'Group': 'Crop'},
            '6': {'Humidity': 'Low', 'Group': 'Crop'}
        }

    def load_data(self) -> pd.DataFrame:
        """
        Crawls the directory structure and loads spectral data.
        Returns a consolidated DataFrame.
        """
        all_data = []
        
        # Walk through all directories
        for root, dirs, files in os.walk(self.root_dir):
            for file in files:
                if file in ['data_vegetation.csv', 'data_soil.csv']:
                    file_path = os.path.join(root, file)
                    try:
                        data = self._process_file(file_path, root, file)
                        if data is not None:
                            all_data.append(data)
                    except Exception as e:
                        print(f"Error processing {file_path}: {e}")

        if not all_data:
            return pd.DataFrame()

        combined_df = pd.concat(all_data, ignore_index=True)
        return combined_df

    def _process_file(self, file_path: str, root: str, filename: str) -> pd.DataFrame:
        """
        Parses a single CSV file and enriches it with metadata.
        """
        try:
            df = pd.read_csv(file_path)
            if df.empty:
                return None
        except pd.errors.EmptyDataError:
            return None

        # Basic cleanup
        if 'Unnamed: 0' in df.columns:
            df = df.drop(columns=['Unnamed: 0'])

        # Clean duplicates based on 'file_name' (image name)
        if 'file_name' in df.columns:
            df = df.drop_duplicates(subset=['file_name'], keep='last')
        
        # Extract Metadata from Path
        try:
            parts = os.path.normpath(root).split(os.sep)
            
            # Reverse search for 'block'
            block_idx = -1
            for i, part in enumerate(parts):
                if 'block' in part.lower():
                    block_idx = i
                    break
            
            if block_idx == -1:
                return None # Not a relevant folder

            date = parts[block_idx - 1] # Parent of block is Date
            block = parts[block_idx]    # The block itself
            
            pot_id = None
            treatment_info = None
            
            # Look for a part that starts with a valid treatment ID
            for part in parts[block_idx:]: # Check 3.1, 4, etc.
                base_id = part.split('.')[0]
                if base_id in self.treatment_map:
                    pot_id = part
                    treatment_info = self.treatment_map[base_id]
                    break
            
            if not treatment_info:
                return None # Not a relevant folder

            df['Date'] = date
            df['Block'] = block
            df['PotID'] = pot_id
            df['Humidity'] = treatment_info['Humidity']
            df['Group'] = treatment_info['Group']
            
            # Determine Component based on filename
            if 'vegetation' in filename:
                df['Component'] = 'Vegetation'
            elif 'soil' in filename:
                df['Component'] = 'Soil'
            else:
                df['Component'] = 'Unknown'
            
            return df
            
        except IndexError:
            return None        
        except Exception as e:
            print(f"Metadata extraction error for {file_path}: {e}")
            return None

if __name__ == "__main__":
    # Test execution
    loader = DataLoader("resources/images")
    df = loader.load_data()
    print("Columns:", df.columns.tolist())
    print("Head:", df.head())
    print("Groups found:", df['Group'].unique())
    print("Data Sources found:", df['DataSource'].unique())
    if not df.empty:
        df.to_csv("resources/analysis/consolidated_data_debug.csv", index=False)
