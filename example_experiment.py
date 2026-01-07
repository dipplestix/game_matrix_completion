import marimo

__generated_with = "0.18.4"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import cvxpy as cp
    import plotly.express as px
    import plotly.graph_objects as go
    import pandas as pd
    return cp, go, mo, np, pd, px


@app.cell
def _(mo):
    mo.md(r"""
    # Experiment Harness Example

    This notebook demonstrates how to use the experiment harness for matrix completion research.
    We'll use **nuclear norm minimization** (Candès & Recht, 2009) as our completion method.

    The harness provides:
    - Consistent train/val/test splits
    - Reproducible seeding
    - Standard metrics (RMSE, MAE, ECE, Brier Score)
    - Support for multiple datasets
    """)
    return


@app.cell
def _():
    from experiment_harness import (
        ExperimentConfig,
        ExperimentRunner,
        SplitConfig,
        list_spinning_top_games,
        run_experiment,
    )
    return (
        ExperimentConfig,
        ExperimentRunner,
        SplitConfig,
        list_spinning_top_games,
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## Step 1: Define the Matrix Completion Method

    We'll implement nuclear norm minimization using CVXPY:

    $$
    \min_X \|X\|_* \quad \text{subject to} \quad X_{ij} = M_{ij} \; \forall (i,j) \in \Omega_{\text{train}}
    $$
    """)
    return


@app.cell
def _(cp, np):
    def nuclear_norm_completion(observed: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Complete a matrix using nuclear norm minimization.

        Args:
            observed: Matrix with observed values (unobserved entries can be anything)
            mask: Boolean mask where True indicates observed entries

        Returns:
            Completed matrix
        """
        n1, n2 = observed.shape

        # Define optimization variable
        X = cp.Variable((n1, n2))

        # Objective: minimize nuclear norm
        objective = cp.Minimize(cp.normNuc(X))

        # Constraint: match observed entries
        obs_rows, obs_cols = np.where(mask)
        obs_values = observed[mask]
        constraints = [X[obs_rows, obs_cols] == obs_values]

        # Solve
        problem = cp.Problem(objective, constraints)
        problem.solve(solver=cp.SCS, verbose=False)

        if X.value is not None:
            return X.value
        else:
            # Fallback: return observed matrix if solver fails
            return observed.copy()
    return (nuclear_norm_completion,)


@app.cell
def _(mo):
    mo.md(r"""
    ## Step 2: Configure the Experiment

    Let's set up an experiment on a game from the Spinning Top dataset.
    """)
    return


@app.cell
def _(list_spinning_top_games, mo):
    # Show available games
    games = list_spinning_top_games()
    game_selector = mo.ui.dropdown(
        options=games,
        value="Kuhn-poker",
        label="Select game:"
    )
    game_selector
    return (game_selector,)


@app.cell
def _(mo):
    obs_rate_slider = mo.ui.slider(
        start=0.1, stop=0.8, step=0.05, value=0.3,
        label="Observation rate:"
    )
    obs_rate_slider
    return (obs_rate_slider,)


@app.cell
def _(mo):
    seed_input = mo.ui.number(value=42, start=0, stop=9999, label="Random seed:")
    seed_input
    return (seed_input,)


@app.cell
def _(
    ExperimentConfig,
    SplitConfig,
    game_selector,
    obs_rate_slider,
    seed_input,
):
    # Create experiment config
    config = ExperimentConfig(
        dataset="spinning_top",
        game_name=game_selector.value,
        observation_rate=obs_rate_slider.value,
        split=SplitConfig(train_ratio=0.7, val_ratio=0.15, test_ratio=0.15),
        seed=seed_input.value,
    )
    config
    return (config,)


@app.cell
def _(mo):
    mo.md(r"""
    ## Step 3: Run the Experiment

    The `ExperimentRunner` handles data loading, splitting, and evaluation.
    """)
    return


@app.cell
def _(ExperimentRunner, config):
    # Setup the experiment
    runner = ExperimentRunner(config).setup()

    # Get split statistics
    stats = runner.get_split_stats()
    stats
    return (runner,)


@app.cell
def _(mo, runner):
    mo.md(f"""
    ### Dataset Info

    | Property | Value |
    |----------|-------|
    | Matrix shape | {runner.shape[0]} × {runner.shape[1]} |
    | Total entries | {runner.shape[0] * runner.shape[1]:,} |
    | Observed entries | {runner.observation_mask.sum():,} |
    | Training entries | {runner.train_mask.sum():,} |
    | Validation entries | {runner.val_mask.sum():,} |
    | Test entries | {runner.test_mask.sum():,} |
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Get Training Data and Run Completion
    """)
    return


@app.cell
def _(mo, nuclear_norm_completion, runner):
    # Get training data
    observed, train_mask = runner.get_training_data()

    mo.output.replace(mo.md("**Running nuclear norm minimization...** (this may take a moment)"))

    # Run matrix completion
    predictions = nuclear_norm_completion(observed, train_mask)

    mo.output.replace(mo.md("**Done!**"))
    return (predictions,)


@app.cell
def _(mo):
    mo.md(r"""
    ## Step 4: Evaluate Results
    """)
    return


@app.cell
def _(predictions, runner):
    # Evaluate predictions
    results = runner.evaluate(predictions)
    print(results.summary())
    return (results,)


@app.cell
def _(mo, results):
    mo.md(f"""
    ### Results Summary

    | Metric | Train | Validation | Test |
    |--------|-------|------------|------|
    | RMSE | {results.train_rmse:.4f} | {results.val_rmse:.4f} | {results.test_rmse:.4f} |
    | MAE | {results.train_mae:.4f} | {results.val_mae:.4f} | {results.test_mae:.4f} |

    | Calibration | Validation | Test |
    |-------------|------------|------|
    | ECE | {results.val_ece:.4f} | {results.test_ece:.4f} |
    | Brier | {results.val_brier:.4f} | {results.test_brier:.4f} |

    **Interpretation:**
    - **RMSE/MAE**: Lower is better. Train should be ~0 (we match observed entries exactly).
    - **ECE**: Expected Calibration Error. Lower means predicted win rates match actual outcomes.
    - **Brier**: Mean squared error of probability predictions. Lower is better.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Step 5: Visualize Results
    """)
    return


@app.cell
def _(go, np, predictions, runner):
    # Sort by mean win rate for nice visualization
    ground_truth = runner.matrix
    order = np.argsort(-ground_truth.mean(axis=1))

    fig_comparison = go.Figure()

    # Ground truth heatmap
    fig_comparison.add_trace(go.Heatmap(
        z=ground_truth[order][:, order],
        colorscale='RdBu',
        zmid=0,
        showscale=False,
        name='Ground Truth',
        visible=True
    ))

    # Predictions heatmap
    fig_comparison.add_trace(go.Heatmap(
        z=predictions[order][:, order],
        colorscale='RdBu',
        zmid=0,
        showscale=False,
        name='Predictions',
        visible=False
    ))

    # Error heatmap
    error = predictions - ground_truth
    fig_comparison.add_trace(go.Heatmap(
        z=error[order][:, order],
        colorscale='RdBu',
        zmid=0,
        showscale=True,
        colorbar=dict(title='Error'),
        name='Error',
        visible=False
    ))

    # Add dropdown menu
    fig_comparison.update_layout(
        title='Matrix Comparison',
        updatemenus=[
            dict(
                active=0,
                buttons=[
                    dict(label='Ground Truth',
                         method='update',
                         args=[{'visible': [True, False, False]}]),
                    dict(label='Predictions',
                         method='update',
                         args=[{'visible': [False, True, False]}]),
                    dict(label='Error',
                         method='update',
                         args=[{'visible': [False, False, True]}]),
                ],
                x=0.1,
                y=1.15,
            )
        ],
        height=500,
        width=550,
        yaxis=dict(autorange='reversed'),
    )
    fig_comparison
    return


@app.cell
def _(go, predictions, runner):
    # Scatter plot: predicted vs actual
    test_mask = runner.test_mask
    actual_test = runner.matrix[test_mask]
    pred_test = predictions[test_mask]

    fig_scatter = go.Figure()
    fig_scatter.add_trace(go.Scatter(
        x=actual_test,
        y=pred_test,
        mode='markers',
        marker=dict(size=5, opacity=0.5),
        name='Test predictions'
    ))

    # Perfect prediction line
    fig_scatter.add_trace(go.Scatter(
        x=[-1, 1],
        y=[-1, 1],
        mode='lines',
        line=dict(dash='dash', color='red'),
        name='Perfect'
    ))

    fig_scatter.update_layout(
        title='Predicted vs Actual (Test Set)',
        xaxis_title='Actual Value',
        yaxis_title='Predicted Value',
        height=450,
        width=500,
    )
    fig_scatter
    return


@app.cell
def _(np, predictions, px, runner):
    # Error distribution
    test_errors = predictions[runner.test_mask] - runner.matrix[runner.test_mask]

    fig_hist = px.histogram(
        x=test_errors,
        nbins=50,
        title='Test Set Error Distribution',
        labels={'x': 'Prediction Error', 'y': 'Count'}
    )
    fig_hist.add_vline(x=0, line_dash='dash', line_color='red')
    fig_hist.add_annotation(
        x=0.7, y=0.9, xref='paper', yref='paper',
        text=f'Mean: {np.mean(test_errors):.4f}<br>Std: {np.std(test_errors):.4f}',
        showarrow=False,
        bgcolor='white',
        bordercolor='gray',
        borderwidth=1
    )
    fig_hist
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Step 6: Calibration Analysis

    For game-theoretic payoff matrices, values represent win rates.
    Good calibration means: if we predict a 0.7 win rate, the actual win rate should be ~0.7.
    """)
    return


@app.cell
def _():
    from experiment_harness import reliability_diagram_data
    return (reliability_diagram_data,)


@app.cell
def _(go, np, predictions, reliability_diagram_data, runner):
    # Get calibration data for test set
    cal_data = reliability_diagram_data(
        predictions, runner.matrix, runner.test_mask,
        n_bins=10, value_range=(-1.0, 1.0)
    )

    fig_cal = go.Figure()

    # Perfect calibration line
    fig_cal.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode='lines',
        line=dict(dash='dash', color='gray'),
        name='Perfect calibration'
    ))

    # Actual calibration
    valid_bins = ~np.isnan(cal_data['bin_accuracies'])
    fig_cal.add_trace(go.Bar(
        x=cal_data['bin_confidences'][valid_bins],
        y=cal_data['bin_accuracies'][valid_bins],
        width=0.08,
        name='Model calibration',
        marker_color='steelblue'
    ))

    fig_cal.update_layout(
        title='Reliability Diagram (Test Set)',
        xaxis_title='Mean Predicted Probability',
        yaxis_title='Actual Probability',
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1]),
        height=450,
        width=500,
        showlegend=True
    )
    fig_cal
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Bonus: Compare Multiple Observation Rates

    Let's see how performance changes with different amounts of observed data.
    """)
    return


@app.cell
def _(
    ExperimentConfig,
    ExperimentRunner,
    game_selector,
    mo,
    nuclear_norm_completion,
    pd,
    seed_input,
):
    # Run experiments at different observation rates
    obs_rates = [0.1, 0.2, 0.3, 0.4, 0.5]
    comparison_results = []

    mo.output.replace(mo.md("**Running comparison experiments...**"))

    for rate in obs_rates:
        _config = ExperimentConfig(
            dataset="spinning_top",
            game_name=game_selector.value,
            observation_rate=rate,
            seed=seed_input.value,
        )
        _runner = ExperimentRunner(_config).setup()
        _observed, _train_mask = _runner.get_training_data()
        _predictions = nuclear_norm_completion(_observed, _train_mask)
        _results = _runner.evaluate(_predictions)

        comparison_results.append({
            'Observation Rate': f"{rate:.0%}",
            'Train RMSE': _results.train_rmse,
            'Val RMSE': _results.val_rmse,
            'Test RMSE': _results.test_rmse,
            'Test ECE': _results.test_ece,
            'Test Brier': _results.test_brier,
        })

    comparison_df = pd.DataFrame(comparison_results)
    mo.output.replace(mo.ui.table(comparison_df, selection=None))
    return (comparison_results,)


@app.cell
def _(comparison_results, go, pd):
    # Plot RMSE vs observation rate
    _df = pd.DataFrame(comparison_results)
    _df['obs_rate_num'] = [0.1, 0.2, 0.3, 0.4, 0.5]

    fig_obs = go.Figure()
    fig_obs.add_trace(go.Scatter(
        x=_df['obs_rate_num'],
        y=_df['Test RMSE'],
        mode='lines+markers',
        name='Test RMSE',
        marker=dict(size=10)
    ))
    fig_obs.add_trace(go.Scatter(
        x=_df['obs_rate_num'],
        y=_df['Val RMSE'],
        mode='lines+markers',
        name='Val RMSE',
        marker=dict(size=10)
    ))

    fig_obs.update_layout(
        title='RMSE vs Observation Rate',
        xaxis_title='Observation Rate',
        yaxis_title='RMSE',
        xaxis=dict(tickformat='.0%'),
        height=400,
        width=550,
    )
    fig_obs
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Summary

    This notebook demonstrated the experiment harness workflow:

    1. **Configure** - Create an `ExperimentConfig` with dataset, observation rate, and seed
    2. **Setup** - Use `ExperimentRunner` to load data and create splits
    3. **Train** - Get training data with `get_training_data()` and run your method
    4. **Evaluate** - Call `evaluate(predictions)` to get all metrics
    5. **Analyze** - Use the results for visualization and comparison

    The harness ensures reproducibility and consistent evaluation across your 18-week study!
    """)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
