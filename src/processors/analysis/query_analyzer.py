import pandas as pd
import re
from collections import defaultdict
from src.processors.analysis.visualizations import plot_bar, plot_pie, plot_line

class QueryAnalyzer:
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.text = " ".join(df['text'].tolist())

    def extract_key_value_pairs(self):
        """
        Extracts structured data like 'Cash 20000' or 'Wheat: 500 tons'
        """
        pattern = r'([A-Za-z\s&]+)\s+([\d,]+(?:\.\d+)?)'
        matches = re.findall(pattern, self.text)
        
        data = []
        for key, val in matches:
            try:
                data.append({
                    "Key": key.strip(),
                    "Value": float(val.replace(",", ""))
                })
            except ValueError:
                continue
        return pd.DataFrame(data)

    def analyze_sections(self):
        """
        Detects high-level sections like 'Assets', 'Liabilities', 'Crops', 'Sales'
        and groups extracted numbers under them.
        """
        lines = self.text.split("\n")
        sections = defaultdict(list)
        current_section = "General"

        for line in lines:
            if re.match(r'^[A-Za-z ]{3,}$', line.strip()):  # Likely a heading
                current_section = line.strip()
            else:
                sections[current_section].append(line.strip())

        return sections

    def visualize_data(self, df):
        """
        Automatically decide visualization based on data type
        """
        if df.empty:
            return "No structured data found."
        
        if len(df) <= 10:  # Small categories
            plot_bar(dict(zip(df["Key"], df["Value"])), title="Extracted Data")
        else:  # Larger dataset
            plot_line(dict(zip(df["Key"], df["Value"])), title="Extracted Trends")

    def actionable_insights(self):
        """
        Provide simple insights based on extracted key-value pairs
        """
        df = self.extract_key_value_pairs()
        if df.empty:
            return {"message": "No structured key-value data found"}

        insights = {
            "highest": df.loc[df["Value"].idxmax()].to_dict(),
            "lowest": df.loc[df["Value"].idxmin()].to_dict(),
            "total": df["Value"].sum(),
            "average": df["Value"].mean()
        }
        return insights
