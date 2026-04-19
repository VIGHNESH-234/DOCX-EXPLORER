import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")

# ---------- Bar Chart ----------
def plot_bar(data: dict, title="Bar Chart", xlabel="Category", ylabel="Value", figsize=(8,5)):
    """
    data: dict of {category: value}
    """
    if not data:
        print("No data to plot")
        return
    
    categories = list(data.keys())
    values = list(data.values())

    fig, ax = plt.subplots(figsize=figsize)
    sns.barplot(x=categories, y=values, palette="viridis", ax=ax)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
    return fig

# ---------- Line Chart ----------
def plot_line(data: dict, title="Line Chart", xlabel="Category", ylabel="Value", figsize=(8,5)):
    if not data:
        print("No data to plot")
        return
    
    categories = list(data.keys())
    values = list(data.values())

    fig, ax = plt.subplots(figsize=figsize)
    sns.lineplot(x=categories, y=values, marker="o", ax=ax)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
    return fig

# ---------- Pie Chart ----------
def plot_pie(data: dict, title="Pie Chart", figsize=(6,6)):
    if not data:
        print("No data to plot")
        return
    
    labels = list(data.keys())
    sizes = list(data.values())

    fig, ax = plt.subplots(figsize=figsize)
    ax.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90, colors=sns.color_palette("pastel"))
    ax.set_title(title)
    ax.axis('equal')  # Equal aspect ratio ensures pie is circular
    plt.tight_layout()
    plt.show()
    return fig

# ---------- Stacked Bar Chart ----------
def plot_stacked_bar(data_dict: dict, title="Stacked Bar Chart", xlabel="Category", ylabel="Value", figsize=(8,5)):
    """
    data_dict: {series_name: {category: value}}
    Example:
    {
        "Revenue": {"Jan": 200, "Feb": 250},
        "Profit": {"Jan": 50, "Feb": 80}
    }
    """
    if not data_dict:
        print("No data to plot")
        return
    
    categories = list(next(iter(data_dict.values())).keys())
    series_names = list(data_dict.keys())
    
    bottom = [0]*len(categories)
    fig, ax = plt.subplots(figsize=figsize)
    
    for series in series_names:
        values = list(data_dict[series].values())
        ax.bar(categories, values, bottom=bottom, label=series)
        bottom = [i+j for i,j in zip(bottom, values)]
    
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
    return fig

# ---------- Generic Trend Plot ----------
def plot_trend(data_dict: dict, title="Trend Plot", xlabel="Category", ylabel="Value", figsize=(8,5)):
    """
    data_dict: {series_name: {category: value}}
    Each series will be a line in the same plot
    """
    if not data_dict:
        print("No data to plot")
        return
    
    categories = list(next(iter(data_dict.values())).keys())
    series_names = list(data_dict.keys())
    
    fig, ax = plt.subplots(figsize=figsize)
    for series in series_names:
        values = list(data_dict[series].values())
        ax.plot(categories, values, marker="o", label=series)
    
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
    return fig
