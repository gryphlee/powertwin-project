# reporting.py
from fpdf import FPDF
import pandas as pd
from datetime import datetime

class PDFReport(FPDF):
    def header(self):
        self.set_font('Arial', 'B', 16)
        self.cell(0, 10, 'PowerTwin Simulation Report', 0, 1, 'C')
        self.set_font('Arial', '', 10)
        self.cell(0, 5, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", 0, 1, 'C')
        self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')

    def add_kpi_section(self, kpis):
        self.set_font('Arial', 'B', 12)
        self.cell(0, 10, '1. Key Performance Indicators (KPIs)', 0, 1, 'L')
        
        self.set_font('Arial', '', 10)
        for key, value in kpis.items():
            self.cell(95, 8, f"  - {key}:", 0, 0, 'L')
            self.set_font('Arial', 'B', 10)
            self.cell(95, 8, str(value), 0, 1, 'R')
            self.set_font('Arial', '', 10)
        self.ln(5)

    def add_maintenance_section(self, suggestions_df):
        self.set_font('Arial', 'B', 12)
        self.cell(0, 10, '2. AI Predictive Maintenance Summary', 0, 1, 'L')

        if suggestions_df.empty:
            self.set_font('Arial', '', 10)
            self.cell(0, 10, '  No critical issues detected. All systems nominal.', 0, 1, 'L')
            return

        # Table Header
        self.set_font('Arial', 'B', 10)
        self.cell(45, 8, 'Component', 1, 0, 'C')
        self.cell(25, 8, 'Health Score', 1, 0, 'C')
        self.cell(80, 8, 'Recommendation', 1, 0, 'C')
        self.cell(40, 8, 'Failure Window', 1, 1, 'C')

        # Table Rows
        self.set_font('Arial', '', 9)
        for index, row in suggestions_df.iterrows():
            self.cell(45, 8, row['Component'], 1, 0, 'L')
            self.cell(25, 8, str(row['Health Score']), 1, 0, 'C')
            self.multi_cell(80, 8, row['Recommendation'], 1, 'L')
            # multi_cell moves the cursor, so we need to reposition for the next cell
            self.set_xy(self.get_x() + 150, self.get_y() - 8)
            self.cell(40, 8, row['Predicted Failure'], 1, 1, 'C')
        self.ln(5)
        
    def add_summary_section(self, overall_health):
        self.set_font('Arial', 'B', 12)
        self.cell(0, 10, '3. Executive Summary & Recommended Actions', 0, 1, 'L')
        
        self.set_font('Arial', '', 10)
        summary_text = (
            f"The 24-hour simulation indicates an overall system health score of {overall_health:.0f}%. "
            "The system effectively met the load demand using a combination of direct PV generation and battery dispatch. "
        )
        
        if overall_health < 70:
            summary_text += (
                "However, the AI detected anomalies that require attention. "
                "Prioritize the actions listed in the maintenance section to mitigate potential downtime. "
                "Further analysis of component stress under these simulated conditions is recommended."
            )
        else:
            summary_text += (
                 "No critical anomalies were detected, suggesting stable operation under the simulated scenario. "
                 "Continue routine monitoring and consider proactive maintenance like PV panel cleaning to maintain optimal performance."
            )
            
        self.multi_cell(0, 6, summary_text, 0, 'L')
        self.ln(5)


def create_report(kpis: dict, suggestions: list, overall_health: float):
    """
    Generates the PDF report and returns it as a byte string.
    """
    suggestions_df = pd.DataFrame(suggestions)
    
    pdf = PDFReport()
    pdf.add_page()
    
    pdf.add_kpi_section(kpis)
    pdf.add_maintenance_section(suggestions_df)
    pdf.add_summary_section(overall_health)
    
    # --- THIS IS THE FIX ---
    # Convert the bytearray (from fpdf) to bytes (for streamlit)
    return bytes(pdf.output(dest='S'))