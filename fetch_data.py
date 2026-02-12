import requests
import json
import os
from pathlib import Path

def fetch_data():
    url = "https://fantasy.premierleague.com/api/bootstrap-static/"
    print(f"Fetching data from {url}...")
    try:
        response = requests.get(url)
        response.raise_for_status()
        
        data = response.json()
        
        # Ensure directory exists
        output_dir = Path("data/raw")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        output_file = output_dir / "bootstrap-static.json"
        
        with open(output_file, "w") as f:
            json.dump(data, f, indent=4)
            
        print(f"Data successfully fetched and saved to {output_file}")
    except requests.exceptions.RequestException as e:
        print(f"Error fetching data: {e}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    fetch_data()
