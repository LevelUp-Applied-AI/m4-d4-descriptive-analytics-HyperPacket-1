"""Core Skills Drill — Descriptive Analytics

Compute summary statistics, plot distributions, and create a correlation
heatmap for the sample sales dataset.

Usage:
    python drill_eda.py
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def compute_summary(df):
    """Compute summary statistics for all numeric columns.

    Args:
        df: pandas DataFrame with at least some numeric columns

    Returns:
        DataFrame containing count, mean, median, std, min, max
        for each numeric column. Save the result to output/summary.csv.
    """
    # Select numeric columns
    num_df = df.select_dtypes(include=[np.number])
    
    # Compute descriptive statistics for all numeric columns
    summary = num_df.agg(['count', 'mean', 'median', 'std', 'min', 'max'])
    summary.to_csv("output/summary.csv")
    
    return summary


def plot_distributions(df, columns, output_path):
    """Create a 2x2 subplot figure with histograms for the specified columns.

    Args:
        df: pandas DataFrame
        columns: list of 4 column names to plot (use numeric columns)
        output_path: file path to save the figure (e.g., 'output/distributions.png')

    Returns:
        None — saves the figure to output_path
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    for i, col in enumerate(columns):
        if i >= 4:
            break
        sns.histplot(data=df, x=col, kde=True, ax=axes[i])
        axes[i].set_title(f"Distribution of {col}")
        
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_correlation(df, output_path):
    """Compute Pearson correlation matrix and visualize as a heatmap.

    Args:
        df: pandas DataFrame with numeric columns
        output_path: file path to save the figure (e.g., 'output/correlation.png')

    Returns:
        None — saves the figure to output_path
    """
    num_df = df.select_dtypes(include=[np.number])
    corr = num_df.corr(method='pearson')
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", square=True)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def main():
    """Load data, compute summary, and generate all plots."""
    os.makedirs("output", exist_ok=True)

    # Load the CSV
    df = pd.read_csv("data/sample_sales.csv")
    
    # Add extra numeric columns to have 4 for the plot
    if 'total_sales' not in df.columns:
        df['total_sales'] = df['quantity'] * df['unit_price']
    if 'month' not in df.columns:
        df['month'] = pd.to_datetime(df['date']).dt.month
    
    # Compute summary
    compute_summary(df)
    
    # Generate distribution plots for 4 numeric columns
    columns_to_plot = ['quantity', 'unit_price', 'total_sales', 'month']
    plot_distributions(df, columns_to_plot, "output/distributions.png")
    
    # Generate correlation heatmap
    plot_correlation(df, "output/correlation.png")


if __name__ == "__main__":
    main()
