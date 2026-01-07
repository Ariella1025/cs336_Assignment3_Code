import json
import os

import matplotlib.pyplot as plt
import numpy as np

def load_isoflops_curves(file_path):
    """Load ISO FLOPS curves from a JSON file.

    Args:
        file_path (str): Path to the JSON file containing ISO FLOPS curves."""
    with open(file_path, 'r') as file:
        isoflops_curves = json.load(file)
    
    parameters = []
    compute_budget = []
    final_loss = []

    for data in isoflops_curves:
        parameters.append(data['parameters'])
        compute_budget.append(data['compute_budget'])
        final_loss.append(data['final_loss'])

    return parameters, compute_budget, final_loss

def best_points_by_budget(compute_budget, parameters, final_loss):
    """Return parameter and loss corresponding to the minimum loss in each compute budget."""

    compute_budget = np.asarray(compute_budget)
    parameters = np.asarray(parameters)
    final_loss = np.asarray(final_loss)

    unique_budgets = np.unique(compute_budget)
    best_params = []
    best_losses = []
    budgets_out = []

    for budget in unique_budgets:
        mask = compute_budget == budget
        if not np.any(mask):
            continue
        idx = np.argmin(final_loss[mask])
        # Retrieve corresponding parameter and loss for this budget
        best_params.append(parameters[mask][idx])
        best_losses.append(final_loss[mask][idx])
        budgets_out.append(budget)

    return np.asarray(budgets_out), np.asarray(best_params), np.asarray(best_losses)


def plot_parameters_vs_loss_by_budget(compute_budget, parameters, final_loss, budgets=None, save_path=None):
    """Plot parameters vs loss for selected compute budgets.

    Args:
        compute_budget (array-like): compute budgets.
        parameters (array-like): parameter counts aligned with compute_budget.
        final_loss (array-like): final loss aligned with compute_budget.
        budgets (list|tuple|None): subset of budgets to plot; default plots all unique budgets.
        save_path (str|None): optional path to save the figure.
    """

    compute_budget = np.asarray(compute_budget)
    parameters = np.asarray(parameters)
    final_loss = np.asarray(final_loss)

    unique_budgets = np.unique(compute_budget) if budgets is None else np.asarray(budgets)
    n = len(unique_budgets)
    if n == 0:
        raise ValueError("No budgets to plot.")

    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows), squeeze=False)

    for ax, budget in zip(axes.flatten(), unique_budgets):
        mask = compute_budget == budget
        ax.scatter(parameters[mask], final_loss[mask], color='tab:blue', alpha=0.75)
        ax.set_xscale('log')
        ax.set_xlabel('Parameters')
        ax.set_ylabel('Final Loss')
        ax.set_title(f'Compute budget = {budget:.1e}')
        ax.grid(True, which='both', linestyle='--', alpha=0.3)

    # Hide unused subplots if budgets do not fill the grid
    for ax in axes.flatten()[n:]:
        ax.set_visible(False)

    fig.suptitle('Parameters vs Final Loss by Compute Budget', fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.97))

    if save_path:
        fig.savefig(save_path, dpi=300)
    return fig

def plot_budget_vs_params_with_fit(budgets, best_params, a, b, save_path=None):
    """Scatter plot of budget vs best parameters with power-law fit overlay."""

    plt.figure(figsize=(7, 4.5))
    plt.scatter(budgets, best_params, color='tab:blue', alpha=0.75, label='Best per budget')
    x_fit = np.logspace(np.log10(np.min(budgets)), np.log10(np.max(budgets)), 200)
    y_fit = a * np.power(x_fit, b)
    plt.plot(x_fit, y_fit, color='red', label=f'Fit: params = {a:.3e} * budget^{b:.3f}')
    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel('Compute Budget')
    plt.ylabel('Parameters (best)')
    plt.title('Best parameters vs compute budget with power-law fit')
    plt.grid(True, which='both', linestyle='--', alpha=0.3)
    plt.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
    return plt.gcf()


def fit_optimal_params_vs_budget(budgets, best_params):
    """Fit power-law relation: best_params = a * budgets ** b (log-log linear)."""

    budgets = np.asarray(budgets, dtype=float)
    best_params = np.asarray(best_params, dtype=float)
    x = np.log10(budgets)
    y = np.log10(best_params)
    b, a_log10 = np.polyfit(x, y, 1)  # y = b*x + a
    a = 10.0 ** a_log10
    return a, b


def predict_optimal_params(a, b, budgets):
    budgets = np.asarray(budgets, dtype=float)
    return a * np.power(budgets, b)


def compute_best_data_volumes(budgets, best_params):
    """Compute theoretical best data volumes D = C / 6 / N for each budget."""

    budgets = np.asarray(budgets, dtype=float)
    best_params = np.asarray(best_params, dtype=float)
    return budgets / 6.0 / best_params


def fit_data_vs_budget(budgets, data_volumes):
    """Fit power-law: data = alpha * budget ** beta via log-log regression."""

    budgets = np.asarray(budgets, dtype=float)
    data_volumes = np.asarray(data_volumes, dtype=float)
    x = np.log10(budgets)
    y = np.log10(data_volumes)
    beta, alpha_log10 = np.polyfit(x, y, 1)
    alpha = 10.0 ** alpha_log10
    return alpha, beta


def plot_budget_vs_data_with_fit(budgets, data_volumes, alpha, beta, save_path=None):
    """Scatter plot of budget vs data volume with power-law fit overlay."""

    plt.figure(figsize=(7, 4.5))
    plt.scatter(budgets, data_volumes, color='tab:green', alpha=0.75, label='Best data per budget')
    x_fit = np.logspace(np.log10(np.min(budgets)), np.log10(np.max(budgets)), 200)
    y_fit = alpha * np.power(x_fit, beta)
    plt.plot(x_fit, y_fit, color='red', label=f'Fit: data = {alpha:.3e} * budget^{beta:.3f}')
    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel('Compute Budget')
    plt.ylabel('Data Volume (D)')
    plt.title('Best data volume vs compute budget with power-law fit')
    plt.grid(True, which='both', linestyle='--', alpha=0.3)
    plt.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
    return plt.gcf()

if __name__ == "__main__":
    file_path = os.path.join(os.path.dirname(__file__), 'isoflops_curves.json')
    parameters, compute_budget, final_loss = load_isoflops_curves(file_path)

    compute_budget = np.asarray(compute_budget, dtype=float)
    parameters = np.asarray(parameters, dtype=float)
    final_loss = np.asarray(final_loss, dtype=float)

    # Plot parameters vs loss grouped by compute budget
    scatter_path = os.path.join(os.path.dirname(__file__), 'isoflops_parameters_vs_loss.png')
    plot_parameters_vs_loss_by_budget(compute_budget, parameters, final_loss, save_path=scatter_path)

    # Extract best (min-loss) point per budget
    budgets_unique, best_params, best_losses = best_points_by_budget(compute_budget, parameters, final_loss)

    # Fit best parameters vs budget with power law: params = a * budget^b
    a_pb, b_pb = fit_optimal_params_vs_budget(budgets_unique, best_params)

    # Plot budget vs best parameters with fitted curve
    fit_path = os.path.join(os.path.dirname(__file__), 'isoflops_best_params_vs_budget_fit.png')
    plot_budget_vs_params_with_fit(budgets_unique, best_params, a_pb, b_pb, save_path=fit_path)
    print(f'Best-params vs budget fit saved to: {fit_path}')
    print(f'Fit coefficients: a={a_pb:.6e}, b={b_pb:.6f}')

    # Predict optimal parameters for specified budgets (1e23, 1e24)
    targets = np.array([1e23, 1e24], dtype=float)
    preds = predict_optimal_params(a_pb, b_pb, targets)
    for B, P in zip(targets, preds):
        print(f'Predicted optimal parameters at budget {B:.0e}: {P:.6e}')
        D = B / 6.0 / P
        print(f'Predicted optimal data volume at budget {B:.0e} (D=C/6/N): {D:.6e}')

    # Compute per-budget best data volumes and print table
    data_volumes = compute_best_data_volumes(budgets_unique, best_params)
    print('Budget→Best Data Table (D=C/6/N for best params):')
    for B, Dv in zip(budgets_unique, data_volumes):
        print(f'  Budget {B:.0e} -> Data {Dv:.6e}')

    # Fit and plot data vs budget
    alpha_d, beta_d = fit_data_vs_budget(budgets_unique, data_volumes)
    data_fit_path = os.path.join(os.path.dirname(__file__), 'isoflops_best_data_vs_budget_fit.png')
    plot_budget_vs_data_with_fit(budgets_unique, data_volumes, alpha_d, beta_d, save_path=data_fit_path)
    print(f'Data vs budget fit saved to: {data_fit_path}')
    print(f'Data fit coefficients: alpha={alpha_d:.6e}, beta={beta_d:.6f}')
    plt.show()

    
