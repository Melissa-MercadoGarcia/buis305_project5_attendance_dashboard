# app.py
# BUIS 305 Project 5 - Education: Student Performance & Attendance Dashboard
# Dataset: 2018-2019_Daily_Attendance_20240429.csv (School Student Daily Attendance - Kaggle)

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Use a simple clean style for charts
sns.set_style("whitegrid")


@st.cache_data
def load_data():
    """
    Load the Kaggle attendance dataset from CSV.
    Make sure the CSV file is in the same folder as app.py.
    """
    df = pd.read_csv("2018-2019_Daily_Attendance_20240429.csv")
    return df


class StudentAnalyzer:
    """
    StudentAnalyzer handles:
    - Cleaning attendance data
    - Computing statistics like attendance rates
    - Creating visualizations and summaries for the Streamlit dashboard
    """

    def __init__(self, df):
        # Keep a copy of the original data and a working copy
        self.raw = df
        self.df = df.copy()
        self.clean_data()

    def clean_data(self):
        """
        Clean and prepare the dataset.
        Steps:
        - Convert Date column to datetime
        - Remove duplicate rows
        - Remove rows with zero or negative enrollment
        - Create attendance-related metrics
        """
        # Convert Date from int (YYYYMMDD) to datetime
        self.df["Date"] = pd.to_datetime(self.df["Date"].astype(str))

        # Drop duplicate rows if any
        self.df.drop_duplicates(inplace=True)

        # Remove any rows where Enrolled <= 0 (not meaningful)
        self.df = self.df[self.df["Enrolled"] > 0]

        # Create new metrics
        self.df["AttendanceRate"] = self.df["Present"] / self.df["Enrolled"]
        self.df["AbsenceRate"] = self.df["Absent"] / self.df["Enrolled"]
        self.df["ReleaseRate"] = self.df["Released"] / self.df["Enrolled"]

    def get_summary_by_school(self):
        """
        Group data by School DBN and compute average metrics.
        Also create a simple risk flag based on average attendance rate.
        """
        summary = (
            self.df.groupby("School DBN")
            .agg(
                avg_enrolled=("Enrolled", "mean"),
                avg_attendance_rate=("AttendanceRate", "mean"),
                avg_absence_rate=("AbsenceRate", "mean"),
                days_recorded=("Date", "nunique"),
            )
            .reset_index()
        )

        # At-risk flag: schools with average attendance < 90%
        summary["at_risk_school"] = summary["avg_attendance_rate"] < 0.90

        return summary

    def get_daily_filtered(self, school_choice, start_date, end_date):
        """
        Return daily records filtered by:
        - School DBN (or "All")
        - Date range
        """
        data = self.df.copy()

        # Make sure start_date and end_date are Pandas Timestamps
        start_date = pd.to_datetime(start_date)
        end_date = pd.to_datetime(end_date)

        if school_choice != "All":
            data = data[data["School DBN"] == school_choice]

        mask = (data["Date"] >= start_date) & (data["Date"] <= end_date)
        data = data.loc[mask].sort_values("Date")

        return data

    def get_at_risk_days(self, threshold=0.85):
        """
        Return daily rows where attendance rate is below the given threshold.
        This highlights days that may indicate at-risk attendance performance.
        """
        return self.df[self.df["AttendanceRate"] < threshold].copy()

    def plot_attendance_trend(self, data):
        """
        Line chart: average attendance rate over time (daily average).
        """
        fig, ax = plt.subplots()
        if data.empty:
            ax.text(0.5, 0.5, "No data for selected filters", ha="center")
            return fig

        daily = data.groupby("Date")["AttendanceRate"].mean().reset_index()
        ax.plot(daily["Date"], daily["AttendanceRate"])
        ax.set_title("Average Attendance Rate Over Time")
        ax.set_xlabel("Date")
        ax.set_ylabel("Attendance Rate")
        fig.autofmt_xdate()

        return fig

    def plot_absence_by_school(self, data, top_n=15):
        """
        Bar chart: top N schools with highest average absence rate.
        """
        fig, ax = plt.subplots()
        if data.empty:
            ax.text(0.5, 0.5, "No data for selected filters", ha="center")
            return fig

        school_summary = (
            data.groupby("School DBN")["AbsenceRate"]
            .mean()
            .sort_values(ascending=False)
            .head(top_n)
        )

        school_summary.plot(kind="bar", ax=ax)
        ax.set_title(f"Top {top_n} Schools by Average Absence Rate")
        ax.set_xlabel("School DBN")
        ax.set_ylabel("Average Absence Rate")
        plt.xticks(rotation=45, ha="right")

        return fig

    def plot_enrollment_vs_absent(self, data):
        """
        Scatter plot: enrollment vs number of absent students.
        """
        fig, ax = plt.subplots()
        if data.empty:
            ax.text(0.5, 0.5, "No data for selected filters", ha="center")
            return fig

        sample = data.sample(n=min(2000, len(data)), random_state=42)

        sns.scatterplot(
            x="Enrolled",
            y="Absent",
            data=sample,
            ax=ax,
        )
        ax.set_title("Enrollment vs Number of Absent Students (Sample)")
        ax.set_xlabel("Enrolled")
        ax.set_ylabel("Absent")

        return fig

    def get_monthly_trend(self, data):
        """
        Return monthly average attendance rates for a line chart or table.
        """
        monthly = (
            data.groupby(data["Date"].dt.to_period("M"))["AttendanceRate"]
            .mean()
            .reset_index()
        )
        monthly["Date"] = monthly["Date"].dt.to_timestamp()
        return monthly


def main():
    # Page title and introduction
    st.title("Education: Student Attendance Performance Dashboard")
    st.write(
        """
        This dashboard analyzes daily student attendance for NYC schools using the
        **School Student Daily Attendance** dataset (2018–2019).

        We treat **attendance rate** as a proxy for student performance and use it
        to highlight patterns, trends, and potential at-risk schools.
        """
    )

    # Load data and initialize analyzer (OOP)
    df = load_data()
    analyzer = StudentAnalyzer(df)

    # Sidebar filters
    st.sidebar.header("Filters")

    # School filter
    schools = sorted(df["School DBN"].unique())
    school_options = ["All"] + schools
    school_choice = st.sidebar.selectbox("Select School", school_options)

    # Date range filter
    min_date = pd.to_datetime(df["Date"].astype(str)).min()
    max_date = pd.to_datetime(df["Date"].astype(str)).max()
    date_range = st.sidebar.date_input(
        "Select Date Range",
        value=[min_date, max_date],
        min_value=min_date,
        max_value=max_date,
    )

    # Attendance threshold for at-risk days
    threshold = st.sidebar.slider(
        "At-Risk Attendance Threshold (Rate)",
        min_value=0.5,
        max_value=0.98,
        value=0.85,
        step=0.01,
    )

    # Handle date_range safely
    if isinstance(date_range, (list, tuple)):
        start_date, end_date = date_range
    else:
        start_date, end_date = min_date, max_date

    # Convert Python date → Pandas Timestamp
    start_date = pd.to_datetime(start_date)
    end_date = pd.to_datetime(end_date)

    # Filter data based on sidebar selections
    filtered_data = analyzer.get_daily_filtered(school_choice, start_date, end_date)

    # High-level KPIs
    st.subheader("Key Attendance Metrics")

    if not filtered_data.empty:
        avg_att = filtered_data["AttendanceRate"].mean()
        avg_abs = filtered_data["AbsenceRate"].mean()
        total_days = filtered_data["Date"].nunique()

        col1, col2, col3 = st.columns(3)
        col1.metric("Average Attendance Rate", f"{avg_att:.1%}")
        col2.metric("Average Absence Rate", f"{avg_abs:.1%}")
        col3.metric("Number of School Days", total_days)
    else:
        st.info("No data available for the selected filters.")

    # Line chart: attendance performance over time
    st.subheader("Attendance Performance Over Time")
    line_fig = analyzer.plot_attendance_trend(filtered_data)
    st.pyplot(line_fig)

    # Bar chart: absence distribution by school
    st.subheader("Absence Rate by School (Top 15)")
    bar_fig = analyzer.plot_absence_by_school(filtered_data)
    st.pyplot(bar_fig)

    # Scatter plot: enrollment vs absent
    st.subheader("Enrollment vs Number of Absent Students")
    scatter_fig = analyzer.plot_enrollment_vs_absent(filtered_data)
    st.pyplot(scatter_fig)

    # At-risk schools and days
    st.subheader("At-Risk Attendance: Schools and Days")
    at_risk_days = analyzer.get_at_risk_days(threshold=threshold)

    # If school filter is applied, narrow at-risk days to that school
    if school_choice != "All":
        at_risk_days = at_risk_days[at_risk_days["School DBN"] == school_choice]

    st.write(
        f"Days with attendance rate below **{threshold:.0%}** "
        f"({'current school only' if school_choice != 'All' else 'all schools'})."
    )

    if not at_risk_days.empty:
        st.dataframe(
            at_risk_days[
                ["School DBN", "Date", "Enrolled", "Present", "Absent", "AttendanceRate"]
            ]
            .sort_values("AttendanceRate")
            .head(50)
        )
    else:
        st.info("No days below the selected at-risk threshold for this filter.")

    # Summary table by school (overall)
    st.subheader("Summary by School (Overall Averages)")

    school_summary = analyzer.get_summary_by_school()
    st.dataframe(
        school_summary.assign(
            avg_attendance_pct=lambda x: (x["avg_attendance_rate"] * 100).round(1),
            avg_absence_pct=lambda x: (x["avg_absence_rate"] * 100).round(1),
        )[
            [
                "School DBN",
                "avg_enrolled",
                "avg_attendance_pct",
                "avg_absence_pct",
                "days_recorded",
                "at_risk_school",
            ]
        ].rename(
            columns={
                "avg_enrolled": "Avg Enrolled",
                "avg_attendance_pct": "Avg Attendance (%)",
                "avg_absence_pct": "Avg Absence (%)",
                "days_recorded": "Days Recorded",
                "at_risk_school": "At-Risk School (Avg Att < 90%)",
            }
        )
    )


if __name__ == "__main__":
    main()
