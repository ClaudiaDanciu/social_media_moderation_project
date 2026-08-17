"""View CSV tables in formatted output."""

from pathlib import Path
import pandas as pd
import sys

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', 20)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', 30)

tables_dir = Path(__file__).parent.parent / "outputs" / "tables"
output_file = Path(__file__).parent.parent / "outputs" / "tables_view.txt"

with open(output_file, 'w') as f:
    csv_files = sorted(tables_dir.glob("*.csv"))
    
    for csv_file in csv_files:
        f.write(f"\n{'='*70}\n")
        f.write(f"{csv_file.name}\n")
        f.write(f"{'='*70}\n")
        
        df = pd.read_csv(csv_file)
        f.write(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns\n\n")
        f.write(str(df.head(20)))
        f.write(f"\n\n")

print(f"Tables saved to: {output_file}")
print("\nOpening file...")
import subprocess
subprocess.run(['less', str(output_file)])
