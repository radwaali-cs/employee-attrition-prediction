"""Cleaning and feature engineering shared by training, API and dashboard."""
import pandas as pd

DROP = ["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"]  # constant or ID


def load(path="data/hr.csv"):
    df = pd.read_csv(path, encoding="utf-8-sig").drop_duplicates()
    return df.drop(columns=DROP)


def engineer(df):
    df = df.copy()
    df["IncomePerJobLevel"] = df["MonthlyIncome"] / df["JobLevel"]
    df["IncomeToPerformance"] = df["MonthlyIncome"] / df["PerformanceRating"]
    df["PromotionGapRatio"] = df["YearsSinceLastPromotion"] / (df["YearsAtCompany"] + 1)
    df["TenureGroup"] = pd.cut(df["YearsAtCompany"], [-1, 2, 7, 100],
                               labels=["short", "medium", "long"]).astype(str)
    return df
