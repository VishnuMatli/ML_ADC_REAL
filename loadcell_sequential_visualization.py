import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from matplotlib.widgets import Button
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import MinMaxScaler

from loadcell_planned_pipeline_adc import (
    BATCH_SIZE,
    EPOCHS,
    WINDOW_SIZE,
    build_rdae,
    create_sequences,
    load_adc_file,
    reconstruct_signal,
    split_signal,
)


DEFAULT_ADC_FILE = Path('/home/vishnu/Desktop/ML/adc_data/535g20250502pm427ms20hz50.txt')
DEFAULT_OUTPUT_DIR = Path('/home/vishnu/Desktop/ML/sequential_visualizations_detailed')
NOMINAL_LOAD_GRAMS = 535.0


def style_axis(axis, title, xlabel=None, ylabel=None):
    axis.set_title(title)
    if xlabel:
        axis.set_xlabel(xlabel)
    if ylabel:
        axis.set_ylabel(ylabel)
    axis.grid(alpha=0.25)


def smooth_residual(residual, window):
    """Calculate an edge-safe centered moving average for residual data."""
    residual = np.asarray(residual, dtype=np.float64).ravel()
    if residual.size == 0:
        return residual

    window = min(int(window), residual.size)
    if window < 1:
        return residual.copy()
    if window % 2 == 0:
        window += 1
        if window > residual.size:
            window -= 2
    if window < 1:
        return residual.copy()

    half = window // 2
    padded = np.pad(residual, (half, half), mode='reflect')
    kernel = np.ones(window, dtype=np.float64) / window
    return np.convolve(padded, kernel, mode='valid')


def animate_lines(figure, axis, lines, x_values, y_values, show):
    if not show:
        return
    plt.show(block=False)
    for line in lines:
        line.set_data([], [])

    points = max(len(values) for values in y_values)
    chunk = max(1, points // 50)
    for end in range(chunk, points + chunk, chunk):
        for line, x_data, y_data in zip(lines, x_values, y_values):
            visible = min(end, len(y_data))
            line.set_data(x_data[:visible], y_data[:visible])
        axis.relim()
        axis.autoscale_view()
        figure.canvas.draw_idle()
        figure.canvas.flush_events()
        plt.pause(0.03)


def show_stage(figure, output_dir, stage_number, stage_name, show):
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f'{stage_number:02d}_{stage_name}.png'

    if show:
        was_interactive = plt.isinteractive()
        plt.ioff()

        advanced = {"value": False}
        button_ax = figure.add_axes([0.84, 0.015, 0.13, 0.055])
        next_button = Button(button_ax, "Next", color="#1565C0", hovercolor="#0D47A1")

        def advance(event=None):
            if advanced["value"]:
                return
            advanced["value"] = True
            if plt.fignum_exists(figure.number):
                plt.close(figure)

        next_button.on_clicked(advance)
        figure.canvas.mpl_connect("close_event", advance)

        figure.tight_layout(rect=(0.0, 0.07, 1.0, 1.0))
        figure.savefig(output_path, dpi=220)
        figure.show()
        while not advanced["value"] and plt.fignum_exists(figure.number):
            figure.canvas.start_event_loop(timeout=0.1)

        if plt.fignum_exists(figure.number):
            plt.close(figure)
        if was_interactive:
            plt.ion()

    else:
        figure.tight_layout()
        figure.savefig(output_path, dpi=220)
        plt.close(figure)

    print(f'Stage {stage_number}: {stage_name} -> {output_path}')
    return output_path


def adc_to_weight(adc_values, nominal_load=NOMINAL_LOAD_GRAMS):
    """Provisional ratio conversion until a calibrated ADC-to-grams map is available."""
    reference_adc = float(np.median(adc_values))
    if reference_adc == 0:
        raise ValueError('Median ADC value is zero; ADC-to-weight conversion cannot be calculated.')
    return np.clip(adc_values / reference_adc * nominal_load, 0.0, None)


def generate_weight_target(raw_weight, smooth_window=31):
    """Generate the target in weight units from the raw weight signal."""
    smooth_window = max(3, int(smooth_window))
    if smooth_window % 2 == 0:
        smooth_window += 1
    kernel = np.ones(smooth_window, dtype=np.float64) / smooth_window
    padded = np.pad(raw_weight, (smooth_window // 2,), mode='edge')
    return np.convolve(padded, kernel, mode='valid')


def export_target_trace(raw_weight, target_weight, output_dir, window_size=31):
    half = window_size // 2
    output_indices = np.arange(len(raw_weight))
    offsets = np.arange(-half, half + 1)
    source_indices = np.clip(output_indices[:, None] + offsets[None, :], 0, len(raw_weight) - 1)
    source_values = raw_weight[source_indices]
    contributions = source_values / window_size
    trace = np.column_stack([
        np.repeat(output_indices, window_size),
        np.tile(offsets, len(raw_weight)),
        source_indices.ravel(),
        source_values.ravel(),
        contributions.ravel(),
        np.repeat(target_weight, window_size),
    ])
    output_path = output_dir / 'target_31_sample_calculation.csv'
    np.savetxt(
        output_path,
        trace,
        delimiter=',',
        header='target_sample_index,window_offset,source_sample_index,source_weight_g,contribution_g,target_weight_g',
        comments='',
        fmt=['%d', '%d', '%d', '%.9f', '%.9f', '%.9f'],
    )
    return output_path


def export_adc_conversion(raw_adc, weight, output_dir):
    reference_adc = float(np.median(raw_adc))
    values = np.column_stack([
        np.arange(len(raw_adc)),
        raw_adc,
        np.full(len(raw_adc), reference_adc),
        raw_adc / reference_adc,
        weight,
    ])
    output_path = output_dir / 'adc_to_weight_every_sample.csv'
    np.savetxt(
        output_path,
        values,
        delimiter=',',
        header='sample_index,raw_adc,median_adc,adc_ratio,converted_weight_g',
        comments='',
        fmt=['%d', '%.0f', '%.9f', '%.12f', '%.9f'],
    )
    return output_path


def export_window_values(output_dir, split_name, raw_input, raw_target, input_windows, target_windows):
    window_ids = np.repeat(np.arange(input_windows.shape[0]), WINDOW_SIZE)
    time_steps = np.tile(np.arange(WINDOW_SIZE), input_windows.shape[0])
    input_flat = input_windows.reshape(-1)
    target_flat = target_windows.reshape(-1)
    raw_input_windows = np.lib.stride_tricks.sliding_window_view(raw_input, WINDOW_SIZE).reshape(-1)
    raw_target_windows = np.lib.stride_tricks.sliding_window_view(raw_target, WINDOW_SIZE).reshape(-1)
    values = np.column_stack([
        window_ids,
        time_steps,
        raw_input_windows,
        raw_target_windows,
        input_flat,
        target_flat,
    ])
    output_path = output_dir / f'{split_name}_all_window_values.csv'
    np.savetxt(
        output_path,
        values,
        delimiter=',',
        header='window_index,time_step,input_weight_g,target_weight_g,input_normalized,target_normalized',
        comments='',
        fmt=['%d', '%d', '%.9f', '%.9f', '%.9f', '%.9f'],
    )
    return output_path


def display_adc_conversion(t, raw_adc, weight, file_name, output_dir, show):
    figure, axes = plt.subplots(2, 2, figsize=(14, 9))

    raw_line = axes[0, 0].plot(t, raw_adc / 1e6, color='#455A64', linewidth=0.8, label='Raw ADC')[0]
    style_axis(axes[0, 0], f'1A. Raw ADC input: {file_name}', 'Sample index', 'ADC (millions of counts)')
    axes[0, 0].legend()

    weight_line = axes[0, 1].plot(t, weight, color='#1565C0', linewidth=1.0, label='Converted weight')[0]
    axes[0, 1].axhline(NOMINAL_LOAD_GRAMS, color='#C62828', linestyle='--', label='Nominal 535 g condition')
    style_axis(axes[0, 1], '1B. ADC converted to weight', 'Sample index', 'Weight (g)')
    axes[0, 1].legend()

    reference_adc = float(np.median(raw_adc))
    first_count = min(10, len(raw_adc))
    conversion_rows = '\n'.join(
        f'{index}: {raw_adc[index]:.0f} / {reference_adc:.0f} x 535 = {weight[index]:.3f} g'
        for index in range(first_count)
    )
    axes[1, 0].axis('off')
    axes[1, 0].text(
        0.02,
        0.98,
        f'Conversion used for every sample:\nweight_g = ADC / median(ADC) x 535 g\nmedian ADC = {reference_adc:.3f}\n\nFirst {first_count} numerical conversions:\n{conversion_rows}',
        va='top',
        family='monospace',
        fontsize=10,
        bbox={'facecolor': '#E3F2FD', 'alpha': 0.9},
    )
    axes[1, 1].axis('off')
    axes[1, 1].text(
        0.02,
        0.98,
        'Interpretation:\n\n1. Read one raw ADC count.\n2. Divide by the median ADC count in this recording.\n3. Multiply the ratio by the nominal 535 g load.\n4. Use the resulting grams in all following stages.\n\nThis is a provisional single-load ratio, not a multi-point sensor calibration.',
        va='top',
        bbox={'facecolor': 'white', 'alpha': 0.88},
    )

    animate_lines(figure, axes[0, 0], [raw_line], [t], [raw_adc / 1e6], show)
    animate_lines(figure, axes[0, 1], [weight_line], [t], [weight], show)
    return show_stage(figure, output_dir, 1, 'adc_to_weight', show)


def display_split(t, weight, counts, window_counts, output_dir, show):
    train_count, val_count, test_count = counts
    figure, axis = plt.subplots(figsize=(14, 6))

    line = axis.plot(t, weight, color='#455A64', linewidth=0.8, label='Weight (g)')[0]
    axis.axvspan(0, train_count, color='#2E7D32', alpha=0.18, label=f'Train: {train_count:,}')
    axis.axvspan(train_count, train_count + val_count, color='#EF6C00', alpha=0.18, label=f'Validation: {val_count:,}')
    axis.axvspan(train_count + val_count, train_count + val_count + test_count, color='#1565C0', alpha=0.18, label=f'Test: {test_count:,}')
    style_axis(axis, '2. Chronological split of weight signal', 'Sample index', 'Weight (g)')
    axis.legend(loc='upper right')
    axis.text(
        0.02,
        0.04,
        f'Window size: {WINDOW_SIZE}\nTrain windows: {window_counts[0]:,}\nValidation windows: {window_counts[1]:,}\nTest windows: {window_counts[2]:,}',
        transform=axis.transAxes,
        bbox={'facecolor': 'white', 'alpha': 0.88},
    )

    animate_lines(figure, axis, [line], [t], [weight], show)
    return show_stage(figure, output_dir, 2, 'weight_chronological_split', show)


def display_target_generation(t, raw_weight, target_weight, output_dir, show):
    residual = raw_weight - target_weight
    window_size = 31
    half = window_size // 2
    view_end = min(1500, len(raw_weight))
    selected_index = min(len(raw_weight) // 2, view_end // 2)
    offsets = np.arange(-half, half + 1)
    source_indices = np.clip(selected_index + offsets, 0, len(raw_weight) - 1)
    source_values = raw_weight[source_indices]
    contributions = source_values / window_size
    manually_calculated_target = contributions.sum()
    figure, axes = plt.subplots(2, 2, figsize=(15, 10))

    raw_line = axes[0, 0].plot(t[:view_end], raw_weight[:view_end], color='#455A64', alpha=0.65, linewidth=0.8, label='Raw converted weight')[0]
    target_line = axes[0, 0].plot(t[:view_end], target_weight[:view_end], color='#1565C0', linewidth=1.8, label='31-sample target')[0]
    axes[0, 0].axvline(selected_index, color='#C62828', linestyle='--', label=f'Explained output sample {selected_index}')
    style_axis(axes[0, 0], '3A. Raw weight and generated target', 'Sample index', 'Weight (g)')
    axes[0, 0].legend()

    bar_container = axes[0, 1].bar(np.arange(window_size), source_values, color='#42A5F5')
    axes[0, 1].axhline(manually_calculated_target, color='#C62828', linestyle='--', label=f'Mean = {manually_calculated_target:.4f} g')
    style_axis(axes[0, 1], f'3B. The exact {window_size} raw values used for target sample {selected_index}', 'Position in 31-value window', 'Weight contribution source (g)')
    axes[0, 1].legend()

    axes[1, 0].axis('off')
    calculation_lines = '\n'.join(
        f'{offset:+3d}: sample {sample_index:5d} = {value:10.5f} g; /31 = {contribution:.7f} g'
        for offset, sample_index, value, contribution in zip(offsets, source_indices, source_values, contributions)
    )
    axes[1, 0].text(
        0.02,
        1.0,
        f'Target calculation for output sample {selected_index}:\n\n' + calculation_lines + f'\n\nSum of 31 contributions = {manually_calculated_target:.7f} g\nStored target value       = {target_weight[selected_index]:.7f} g\nDifference                = {abs(manually_calculated_target - target_weight[selected_index]):.10f} g',
        va='top',
        family='monospace',
        fontsize=8,
        bbox={'facecolor': '#FFF3E0', 'alpha': 0.9},
    )

    residual_line = axes[1, 1].plot(t[:view_end], residual[:view_end], color='#C62828', linewidth=0.8)[0]
    axes[1, 1].axhline(0.0, color='black', linewidth=0.8)
    style_axis(axes[1, 1], '3C. Raw weight - target = residual', 'Sample index', 'Residual weight (g)')
    axes[1, 1].text(
        0.02,
        0.96,
        f'Mean absolute residual: {np.mean(np.abs(residual)):.4f} g\nResidual std: {np.std(residual):.4f} g\nTarget formula: average of 31 values, offsets -15 to +15.\nEdges repeat the nearest endpoint to keep the target length unchanged.',
        transform=axes[1, 1].transAxes,
        va='top',
        bbox={'facecolor': 'white', 'alpha': 0.88},
    )

    animate_lines(figure, axes[0, 0], [raw_line, target_line], [t[:view_end], t[:view_end]], [raw_weight[:view_end], target_weight[:view_end]], show)
    animate_lines(figure, axes[1, 1], [residual_line], [t[:view_end]], [residual[:view_end]], show)
    return show_stage(figure, output_dir, 3, 'target_generation_from_weight', show)


def prepare_windows(weight, target_weight):
    scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    scaler.fit(np.concatenate([weight.reshape(-1, 1), target_weight.reshape(-1, 1)]))
    train_weight, train_target_g, val_weight, val_target_g, test_weight, test_target_g = split_signal(weight, target_weight)
    raw_splits = (train_weight, train_target_g, val_weight, val_target_g, test_weight, test_target_g)

    def normalize(values):
        return scaler.transform(values.reshape(-1, 1)).ravel()

    train_input = create_sequences(normalize(train_weight), WINDOW_SIZE)
    train_target = create_sequences(normalize(train_target_g), WINDOW_SIZE)
    val_input = create_sequences(normalize(val_weight), WINDOW_SIZE)
    val_target = create_sequences(normalize(val_target_g), WINDOW_SIZE)
    test_input = create_sequences(normalize(test_weight), WINDOW_SIZE)
    test_target = create_sequences(normalize(test_target_g), WINDOW_SIZE)
    raw_counts = (len(train_weight), len(val_weight), len(test_weight))
    return scaler, train_input, train_target, val_input, val_target, test_input, test_target, raw_counts, raw_splits


def display_windows(all_splits, selected_window, scaler, output_dir, show):
    train_input, train_target, val_input, val_target, test_input, test_target, raw_splits = all_splits
    raw_train, raw_train_target, raw_val, raw_val_target, raw_test, raw_test_target = raw_splits
    selected_window = int(np.clip(selected_window, 0, min(len(train_input), len(test_input)) - 1))
    figure, axes = plt.subplots(4, 2, figsize=(16, 14))
    matrices = [train_input, train_target, val_input, val_target, test_input, test_target]
    labels = [
        'Train normalized input', 'Train normalized target',
        'Validation normalized input', 'Validation normalized target',
        'Test normalized input', 'Test normalized target',
    ]
    images = []
    for axis, matrix, label in zip(axes.flat[:6], matrices, labels):
        value_min = float(np.min(matrix))
        value_max = float(np.max(matrix))
        image = axis.imshow(
            matrix.T,
            aspect='auto',
            interpolation='nearest',
            cmap='viridis',
            vmin=value_min,
            vmax=value_max if value_max > value_min else value_min + 1e-9,
        )
        images.append(image)
        style_axis(axis, f'4. {label} [{value_min:.3f}, {value_max:.3f}]', 'Window index', 'Time step')

    raw_window = raw_train[selected_window:selected_window + WINDOW_SIZE]
    target_window = raw_train_target[selected_window:selected_window + WINDOW_SIZE]
    input_normalized = train_input[selected_window]
    target_normalized = train_target[selected_window]
    axes[3, 0].plot(raw_window, marker='o', label='Input weight (g)')
    axes[3, 0].plot(target_window, marker='.', label='Target weight (g)')
    style_axis(axes[3, 0], f'4G. Selected training window #{selected_window}', 'Timestep', 'Weight (g)')
    axes[3, 0].legend()

    value_rows = '\n'.join(
        f'{index:02d} {raw_window[index]:8.3f} {target_window[index]:8.3f} {input_normalized[index]:.5f} {target_normalized[index]:.5f}'
        for index in range(WINDOW_SIZE)
    )
    axes[3, 1].axis('off')
    axes[3, 1].text(
        0.0,
        1.0,
        f'Every timestep in selected window\nstep input_g target_g input_norm target_norm\n{value_rows}\n\n'
        f'Normalization: (weight - {scaler.data_min_[0]:.4f}) / {scaler.data_range_[0]:.4f}\n'
        'All windows are exported to split-specific CSV files.',
        va='top',
        family='monospace',
        fontsize=8,
        bbox={'facecolor': '#E3F2FD', 'alpha': 0.9},
    )
    figure.suptitle(
        f'All windows: train={len(train_input):,}, validation={len(val_input):,}, test={len(test_input):,}; each window has {WINDOW_SIZE} timesteps',
        fontsize=14,
    )
    return show_stage(figure, output_dir, 4, 'all_weight_windows', show)


class LiveTrainingWindow:
    def __init__(self, output_dir, show, scaler, epochs):
        self.output_dir = output_dir
        self.show = show
        self.scaler = scaler
        self.epochs = epochs
        self.figure = None
        self.axes = None
        self.train_loss = []
        self.validation_loss = []
        self.batch_records = []
        self.epoch_records = []
        self.all_batch_mse = []
        self.all_gradient_norms = []
        self.all_parameter_norms = []
        self.last_target_values = None
        self.last_prediction_values = None
        self.last_gradient_norm = 0.0
        self.last_batch_mse = 0.0

    def grams(self, normalized_values):
        values = np.asarray(normalized_values).reshape(-1, 1)
        return self.scaler.inverse_transform(values).ravel()

    def refresh_training_view(self, epoch, batch_index, batch_count, batch_mse, gradient_norm, y_true, y_pred, sse, element_count):
        if not self.show:
            return
        ax_epoch, ax_batch, ax_gradient, ax_parameter, ax_example, ax_calculation = self.axes.flat
        ax_epoch.clear()
        ax_epoch.plot(np.arange(1, len(self.train_loss) + 1), self.train_loss, marker='o', markersize=3, label='Train epoch MSE')
        ax_epoch.plot(np.arange(1, len(self.validation_loss) + 1), self.validation_loss, marker='o', markersize=3, label='Validation epoch MSE')
        style_axis(ax_epoch, 'Epoch errors (MSE on normalized weights)', 'Epoch', 'Squared normalized-weight error')
        ax_epoch.legend(fontsize=8)

        ax_batch.clear()
        ax_batch.plot(self.all_batch_mse, color='#EF6C00', linewidth=0.8)
        ax_batch.scatter([len(self.all_batch_mse) - 1], [batch_mse], color='#C62828', s=25)
        style_axis(ax_batch, 'Training error after each batch', 'Batch update across all epochs', 'Batch MSE')

        ax_gradient.clear()
        ax_gradient.plot(self.all_gradient_norms, color='#2E7D32', linewidth=0.8)
        style_axis(ax_gradient, 'Gradient magnitude used to update model weights', 'Batch update across all epochs', 'Global gradient norm')

        ax_parameter.clear()
        ax_parameter.plot(self.all_parameter_norms, color='#6A1B9A', linewidth=0.8)
        style_axis(ax_parameter, 'Model parameter norm after each optimizer update', 'Batch update across all epochs', 'Global parameter norm')

        ax_example.clear()
        true_grams = self.grams(y_true[0])
        pred_grams = self.grams(y_pred[0])
        ax_example.plot(true_grams, marker='o', markersize=2, label='Target weight (g)')
        ax_example.plot(pred_grams, marker='.', markersize=3, label='Current prediction (g)')
        style_axis(ax_example, 'Current batch example in grams', 'Timestep', 'Weight (g)')
        ax_example.legend(fontsize=8)
        self.figure.suptitle(
            f'Epoch {epoch + 1}/{self.epochs} | batch {batch_index + 1}/{batch_count} | '
            f'batch MSE={batch_mse:.7f} | gradient norm={gradient_norm:.5f}',
            fontsize=12,
        )
        ax_calculation.clear()
        ax_calculation.axis('off')
        ax_calculation.text(
            0.02,
            0.96,
            f'Current error arithmetic\n\n'
            f'SSE = sum((target - prediction)^2)\n   = {sse:.9f}\n'
            f'Elements = {element_count:,}\n'
            f'MSE = SSE / elements\n    = {batch_mse:.9f}\n\n'
            f'Gradient norm = {gradient_norm:.7f}\n'
            f'Parameter norm after update = {self.all_parameter_norms[-1]:.7f}\n\n'
            'The MSE is calculated in normalized units.\nThe example plot shows the same window in grams.',
            va='top',
            fontsize=10,
            bbox={'facecolor': '#FFF3E0', 'alpha': 0.9},
        )
        self.figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
        self.figure.canvas.draw_idle()
        self.figure.canvas.flush_events()
        plt.pause(0.01)

    def fit(self, model, train_input, train_target, val_input, val_target):
        batch_count = (len(train_input) + BATCH_SIZE - 1) // BATCH_SIZE
        if self.show:
            self.figure, self.axes = plt.subplots(2, 3, figsize=(16, 10))
            self.figure.canvas.manager.set_window_title('Stage 5 - R-DAE batch and epoch training process')
            plt.ion()
            self.figure.show()

        for epoch in range(self.epochs):
            permutation = np.random.permutation(len(train_input))
            epoch_sse = 0.0
            epoch_elements = 0
            for batch_index, start in enumerate(range(0, len(permutation), BATCH_SIZE)):
                indices = permutation[start:start + BATCH_SIZE]
                input_batch = tf.convert_to_tensor(train_input[indices, :, None], dtype=tf.float32)
                target_batch = tf.convert_to_tensor(train_target[indices, :, None], dtype=tf.float32)

                with tf.GradientTape() as tape:
                    prediction = model(input_batch, training=True)
                    squared_error = tf.square(target_batch - prediction)
                    batch_sse_tensor = tf.reduce_sum(squared_error)
                    batch_mse_tensor = tf.reduce_mean(squared_error)

                gradients = tape.gradient(batch_mse_tensor, model.trainable_variables)
                gradient_norm_tensor = tf.linalg.global_norm([gradient for gradient in gradients if gradient is not None])
                model.optimizer.apply_gradients(
                    (gradient, variable)
                    for gradient, variable in zip(gradients, model.trainable_variables)
                    if gradient is not None
                )
                parameter_norm = float(tf.linalg.global_norm(model.trainable_variables).numpy())

                batch_sse = float(batch_sse_tensor.numpy())
                element_count = int(np.prod(target_batch.shape))
                batch_mse = batch_sse / element_count
                gradient_norm = float(gradient_norm_tensor.numpy())
                target_values = target_batch.numpy()
                predicted_values = prediction.numpy()
                batch_mae_g = float(np.mean(np.abs(self.grams(target_values) - self.grams(predicted_values))))
                epoch_sse += batch_sse
                epoch_elements += element_count
                self.all_batch_mse.append(batch_mse)
                self.all_gradient_norms.append(gradient_norm)
                self.all_parameter_norms.append(parameter_norm)
                self.last_target_values = target_values
                self.last_prediction_values = predicted_values
                self.last_gradient_norm = gradient_norm
                self.last_batch_mse = batch_mse
                self.batch_records.append([epoch + 1, batch_index + 1, batch_mse, batch_mae_g, gradient_norm, parameter_norm, batch_sse, element_count])
                self.refresh_training_view(
                    epoch, batch_index, batch_count, batch_mse, gradient_norm,
                    target_values, predicted_values, batch_sse, element_count,
                )

            train_epoch_mse = epoch_sse / max(epoch_elements, 1)
            validation_sse = 0.0
            validation_elements = 0
            validation_batches = (len(val_input) + BATCH_SIZE - 1) // BATCH_SIZE
            for val_batch_index, val_start in enumerate(range(0, len(val_input), BATCH_SIZE)):
                x_val = tf.convert_to_tensor(val_input[val_start:val_start + BATCH_SIZE, :, None], dtype=tf.float32)
                y_val = tf.convert_to_tensor(val_target[val_start:val_start + BATCH_SIZE, :, None], dtype=tf.float32)
                val_prediction = model(x_val, training=False)
                val_error = tf.square(y_val - val_prediction)
                val_sse = float(tf.reduce_sum(val_error).numpy())
                val_elements = int(np.prod(y_val.shape))
                validation_sse += val_sse
                validation_elements += val_elements
                self.batch_records.append([
                    epoch + 1,
                    -(val_batch_index + 1),
                    val_sse / val_elements,
                    float(np.mean(np.abs(self.grams(y_val.numpy()) - self.grams(val_prediction.numpy())))),
                    0.0,
                    float(tf.linalg.global_norm(model.trainable_variables).numpy()),
                    val_sse,
                    val_elements,
                ])
                if self.show:
                    self.figure.suptitle(
                        f'Epoch {epoch + 1}/{self.epochs} | validation batch {val_batch_index + 1}/{validation_batches}',
                        fontsize=12,
                    )
                    self.figure.canvas.draw_idle()
                    self.figure.canvas.flush_events()
                    plt.pause(0.005)

            val_epoch_mse = validation_sse / max(validation_elements, 1)
            self.train_loss.append(train_epoch_mse)
            self.validation_loss.append(val_epoch_mse)
            self.epoch_records.append([
                epoch + 1,
                epoch_sse,
                epoch_elements,
                train_epoch_mse,
                validation_sse,
                validation_elements,
                val_epoch_mse,
            ])
            if self.show:
                self.refresh_training_view(
                    epoch, batch_count - 1, batch_count,
                    train_epoch_mse, self.all_gradient_norms[-1],
                    target_values, predicted_values, epoch_sse, epoch_elements,
                )

        output_path = self.output_dir / 'training_batch_error_trace.csv'
        np.savetxt(
            output_path,
            np.asarray(self.batch_records),
            delimiter=',',
            header='epoch,batch_number_positive_train_negative_validation,batch_mse_normalized,batch_mae_g,gradient_global_norm,parameter_global_norm_after_update,squared_error_sum,error_element_count',
            comments='',
            fmt=['%d', '%d', '%.10f', '%.8f', '%.8f', '%.8f', '%.10f', '%d'],
        )
        np.savetxt(
            self.output_dir / 'training_epoch_error_trace.csv',
            np.asarray(self.epoch_records),
            delimiter=',',
            header='epoch,training_squared_error_sum,training_error_element_count,training_mse,validation_squared_error_sum,validation_error_element_count,validation_mse',
            comments='',
            fmt=['%d', '%.10f', '%d', '%.10f', '%.10f', '%d', '%.10f'],
        )

        if self.show:
            show_stage(self.figure, self.output_dir, 5, 'rdae_training_process', True)
        else:
            figure, axes = plt.subplots(2, 3, figsize=(16, 10))
            epoch_numbers = np.arange(1, len(self.train_loss) + 1)
            axes[0, 0].plot(epoch_numbers, self.train_loss, marker='o', label='Train epoch MSE')
            axes[0, 0].plot(epoch_numbers, self.validation_loss, marker='o', label='Validation epoch MSE')
            style_axis(axes[0, 0], 'Epoch errors', 'Epoch', 'MSE')
            axes[0, 0].legend()
            axes[0, 1].plot(self.all_batch_mse, linewidth=0.8)
            style_axis(axes[0, 1], 'Batch errors', 'Batch update', 'MSE')
            axes[1, 0].plot(self.all_gradient_norms, linewidth=0.8)
            style_axis(axes[1, 0], 'Gradient norms', 'Batch update', 'Global norm')
            axes[1, 1].plot(self.all_parameter_norms, linewidth=0.8)
            style_axis(axes[1, 1], 'Model parameter norms', 'Batch update', 'Global norm')
            axes[0, 2].axis('off')
            axes[0, 2].text(0.03, 0.95, f'MSE = sum((target - prediction)^2) / number of elements\nBatch trace: {output_path}\nEpoch trace: {self.output_dir / "training_epoch_error_trace.csv"}', va='top')
            axes[1, 2].plot(self.grams(self.last_target_values[0]), marker='o', markersize=2, label='Target weight (g)')
            axes[1, 2].plot(self.grams(self.last_prediction_values[0]), marker='.', markersize=3, label='Prediction weight (g)')
            style_axis(axes[1, 2], f'Current example; batch MSE={self.last_batch_mse:.7f}', 'Timestep', 'Weight (g)')
            axes[1, 2].legend(fontsize=8)
            show_stage(figure, self.output_dir, 5, 'rdae_training_process', False)

        return self


def display_rdae_activations(model, test_input, output_dir, show, selected_window=0):
    layer_names = [
        'encoder_lstm_1',
        'bottleneck',
        'repeat_bottleneck',
        'decoder_lstm_1',
        'decoder_lstm_2',
        'reconstruction_head',
    ]
    activation_model = tf.keras.Model(
        model.input,
        [model.get_layer(name).output for name in layer_names],
    )
    selected_window = int(np.clip(selected_window, 0, len(test_input) - 1))
    input_window = test_input[selected_window]
    outputs = activation_model.predict(input_window[None, :, None], verbose=0)
    layer_values = dict(zip(layer_names, outputs))

    activation_csv = output_dir / 'rdae_layer_activations.csv'
    with activation_csv.open('w', newline='', encoding='utf-8') as output_file:
        writer = csv.writer(output_file)
        writer.writerow(['window_index', 'layer', 'time_step', 'unit', 'activation'])
        writer.writerows([[selected_window, 'normalized_input', time_index, 0, value]
                          for time_index, value in enumerate(input_window)])
        for layer_name, values in layer_values.items():
            values = np.asarray(values[0])
            if values.ndim == 1:
                writer.writerows([[selected_window, layer_name, -1, unit, value]
                                  for unit, value in enumerate(values)])
            else:
                writer.writerows([[selected_window, layer_name, time_index, unit, values[time_index, unit]]
                                  for time_index in range(values.shape[0])
                                  for unit in range(values.shape[1])])

    figure, axes = plt.subplots(4, 2, figsize=(15, 13))
    axes = axes.flat
    axes[0].plot(input_window, color='#455A64')
    style_axis(axes[0], '6A. Normalized weight window entering network', 'Time step', 'Normalized weight')

    for axis, layer_name in zip(axes[1:7], layer_names):
        values = np.asarray(layer_values[layer_name][0])
        if values.ndim == 1:
            axis.bar(np.arange(len(values)), values, color='#1565C0')
            style_axis(axis, f'{layer_name}: 24-value bottleneck vector', 'Unit', 'Activation')
        else:
            axis.imshow(values.T, aspect='auto', interpolation='nearest', cmap='coolwarm')
            style_axis(axis, f'{layer_name}: activations at each time step', 'Time step', 'LSTM unit')

    axes[7].axis('off')
    axes[7].text(
        0.02,
        0.96,
        'What the R-DAE computes\n\n'
        '1. Encoder LSTM reads the 32 normalized weights and keeps a hidden state at each step.\n'
        '2. Bottleneck compresses the window into 24 learned values.\n'
        '3. RepeatVector copies those 24 values across 32 output time steps.\n'
        '4. Decoder LSTMs expand the representation into a sequence.\n'
        '5. Output layer predicts one normalized target weight per timestep.\n\n'
        f'All displayed activations for this window are saved in:\n{activation_csv}',
        va='top',
        fontsize=10,
        bbox={'facecolor': '#E3F2FD', 'alpha': 0.9},
    )
    figure.suptitle(f'6. R-DAE internal forward pass for test window #{selected_window}', fontsize=14)
    return show_stage(figure, output_dir, 6, 'rdae_internal_activations', show)


def display_weight_reconstruction(model, scaler, test_input, test_target, test_raw_weight, test_raw_target, output_dir, show, selected_window=0):
    model_input = test_input.reshape(-1, WINDOW_SIZE, 1)
    prediction_batches = []
    figure, axes = plt.subplots(3, 2, figsize=(16, 13))
    test_length = len(test_input) + WINDOW_SIZE - 1
    target_norm = reconstruct_signal(test_target.reshape(-1, WINDOW_SIZE, 1), test_length, WINDOW_SIZE)
    noisy_norm = reconstruct_signal(test_input.reshape(-1, WINDOW_SIZE, 1), test_length, WINDOW_SIZE)
    target_weight = scaler.inverse_transform(target_norm.reshape(-1, 1)).ravel()
    noisy_weight = scaler.inverse_transform(noisy_norm.reshape(-1, 1)).ravel()
    raw_windows = np.lib.stride_tricks.sliding_window_view(test_raw_weight, WINDOW_SIZE)
    target_windows_g = np.lib.stride_tricks.sliding_window_view(test_raw_target, WINDOW_SIZE)

    view_end = min(500, len(target_weight) - WINDOW_SIZE // 2)
    x_values = np.arange(view_end - WINDOW_SIZE // 2)
    axes[0, 0].plot(x_values, noisy_weight[WINDOW_SIZE // 2:view_end], label='Raw converted weight', alpha=0.65)
    axes[0, 0].plot(x_values, target_weight[WINDOW_SIZE // 2:view_end], label='Generated target weight', linewidth=2)
    output_line = axes[0, 0].plot([], [], label='R-DAE output weight', linewidth=1.5)[0]
    style_axis(axes[0, 0], '7A. Full test signal after overlap averaging', 'Test-sample index', 'Weight (g)')
    axes[0, 0].legend()
    if show:
        plt.show(block=False)

    for batch_start in range(0, len(model_input), BATCH_SIZE):
        prediction = np.clip(model.predict(model_input[batch_start:batch_start + BATCH_SIZE], verbose=0), 0.0, 1.0)
        prediction_batches.append(prediction)

        if show:
            partial = np.concatenate(prediction_batches, axis=0)
            partial_length = len(partial) + WINDOW_SIZE - 1
            partial_norm = reconstruct_signal(partial, partial_length, WINDOW_SIZE)
            partial_weight = scaler.inverse_transform(partial_norm.reshape(-1, 1)).ravel()
            partial_end = min(view_end, len(partial_weight))
            visible_x = np.arange(partial_end - WINDOW_SIZE // 2)
            output_line.set_data(visible_x, partial_weight[WINDOW_SIZE // 2:partial_end])
            axes[0, 0].relim()
            axes[0, 0].autoscale_view()
            figure.suptitle(f'7. Reconstruction live | windows {min(batch_start + BATCH_SIZE, len(model_input))}/{len(model_input)}', fontsize=14)
            figure.canvas.draw_idle()
            figure.canvas.flush_events()
            plt.pause(0.05)

    predictions = np.concatenate(prediction_batches, axis=0)
    reconstructed_norm = np.clip(reconstruct_signal(predictions, test_length, WINDOW_SIZE), 0.0, 1.0)
    reconstructed_weight = scaler.inverse_transform(reconstructed_norm.reshape(-1, 1)).ravel()

    valid_start = WINDOW_SIZE // 2
    valid_end = len(target_weight) - WINDOW_SIZE // 2
    mae_noisy = mean_absolute_error(target_weight[valid_start:valid_end], noisy_weight[valid_start:valid_end])
    mae_output = mean_absolute_error(target_weight[valid_start:valid_end], reconstructed_weight[valid_start:valid_end])

    output_line.set_data(x_values, reconstructed_weight[valid_start:view_end])
    axes[0, 0].relim()
    axes[0, 0].autoscale_view()

    residual = noisy_weight - reconstructed_weight
    axes[0, 1].plot(np.arange(valid_start, valid_end), residual[valid_start:valid_end], color='#C62828', linewidth=0.8)
    axes[0, 1].axhline(0.0, color='black', linewidth=0.8)
    style_axis(axes[0, 1], '7B. Raw input minus R-DAE output residual', 'Test-sample index', 'Residual weight (g)')

    selected_window = int(np.clip(selected_window, 0, len(test_input) - 1))
    selected_input = test_input[selected_window]
    selected_target = test_target[selected_window]
    selected_prediction = predictions[selected_window, :, 0]
    selected_raw = raw_windows[selected_window]
    selected_target_g = target_windows_g[selected_window]
    selected_prediction_g = scaler.inverse_transform(selected_prediction.reshape(-1, 1)).ravel()
    axes[1, 0].plot(selected_raw, marker='o', label='Raw weight (g)')
    axes[1, 0].plot(selected_target_g, marker='.', label='Target weight (g)')
    axes[1, 0].plot(selected_prediction_g, marker='x', label='Predicted output (g)')
    style_axis(axes[1, 0], f'7C. Step-by-step values for test window #{selected_window}', 'Timestep in 32-value window', 'Weight (g)')
    axes[1, 0].legend(fontsize=8)

    axes[1, 1].plot(selected_input, marker='o', label='Input normalized')
    axes[1, 1].plot(selected_target, marker='.', label='Target normalized')
    axes[1, 1].plot(selected_prediction, marker='x', label='Prediction normalized')
    style_axis(axes[1, 1], '7D. Same window inside the neural network', 'Timestep', 'Normalized value [0, 1]')
    axes[1, 1].legend(fontsize=8)

    selected_sample = min(max(WINDOW_SIZE, test_length // 3), test_length - WINDOW_SIZE)
    covering_starts = np.arange(max(0, selected_sample - WINDOW_SIZE + 1), min(selected_sample + 1, len(predictions)))
    local_offsets = selected_sample - covering_starts
    overlap_values_norm = predictions[covering_starts, local_offsets, 0]
    overlap_values_g = scaler.inverse_transform(overlap_values_norm.reshape(-1, 1)).ravel()
    reconstructed_at_sample = float(np.mean(overlap_values_g))
    axes[2, 0].bar(np.arange(len(overlap_values_g)), overlap_values_g, color='#42A5F5')
    axes[2, 0].axhline(reconstructed_at_sample, color='#C62828', linestyle='--', label=f'Mean output = {reconstructed_at_sample:.4f} g')
    style_axis(axes[2, 0], f'7E. Overlap averaging at test sample {selected_sample}', 'Window contributing to sample', 'Predicted weight (g)')
    axes[2, 0].legend(fontsize=8)
    axes[2, 0].text(
        0.02,
        0.96,
        f'{len(overlap_values_g)} windows cover this sample.\nOutput = sum(window predictions) / count.',
        transform=axes[2, 0].transAxes,
        va='top',
        bbox={'facecolor': 'white', 'alpha': 0.85},
    )

    value_rows = '\n'.join(
        f'{step:02d} {selected_raw[step]:8.3f} {selected_target_g[step]:8.3f} '
        f'{selected_input[step]:.5f} {selected_prediction[step]:.5f} {selected_prediction_g[step]:8.3f}'
        for step in range(WINDOW_SIZE)
    )
    axes[2, 1].axis('off')
    axes[2, 1].text(
        0.0,
        1.0,
        'Every value in selected test window\nstep raw_g target_g input_norm output_norm output_g\n' + value_rows,
        va='top',
        family='monospace',
        fontsize=7,
        bbox={'facecolor': '#FFF3E0', 'alpha': 0.9},
    )

    test_window_values = np.column_stack([
        np.repeat(np.arange(len(test_input)), WINDOW_SIZE),
        np.tile(np.arange(WINDOW_SIZE), len(test_input)),
        raw_windows.reshape(-1),
        target_windows_g.reshape(-1),
        test_input.reshape(-1),
        test_target.reshape(-1),
        predictions.reshape(-1),
        scaler.inverse_transform(predictions.reshape(-1, 1)).ravel(),
    ])
    np.savetxt(
        output_dir / 'test_window_predictions_all_values.csv',
        test_window_values,
        delimiter=',',
        header='window_index,time_step,input_weight_g,target_weight_g,input_normalized,target_normalized,output_normalized,output_weight_g',
        comments='',
        fmt=['%d', '%d', '%.9f', '%.9f', '%.9f', '%.9f', '%.9f', '%.9f'],
    )

    show_stage(figure, output_dir, 7, 'weight_reconstruction_step_by_step', show)
    return {
        'raw_weight': noisy_weight,
        'target_weight': target_weight,
        'output_weight': reconstructed_weight,
        'predictions': predictions,
        'test_windows_raw': raw_windows,
        'test_windows_target': target_windows_g,
        'mae_noisy': mae_noisy,
        'mae_output': mae_output,
        'valid_start': valid_start,
        'valid_end': valid_end,
    }


def display_degradation_reason(reconstruction, raw_weight, target_weight, output_dir, show):
    valid_start = reconstruction['valid_start']
    valid_end = reconstruction['valid_end']
    raw_segment = reconstruction['raw_weight'][valid_start:valid_end]
    target_segment = reconstruction['target_weight'][valid_start:valid_end]
    output_segment = reconstruction['output_weight'][valid_start:valid_end]
    residual_segment = raw_segment - target_segment

    x = np.arange(len(output_segment), dtype=np.float64)
    raw_slope = float(np.polyfit(x, raw_segment, 1)[0]) if len(x) > 1 else 0.0
    target_slope = float(np.polyfit(x, target_segment, 1)[0]) if len(x) > 1 else 0.0
    residual_slope = float(np.polyfit(x, residual_segment, 1)[0]) if len(x) > 1 else 0.0

    figure, axes = plt.subplots(2, 2, figsize=(14, 9))
    axes[0, 0].plot(x, raw_segment, label='Raw weight', alpha=0.7)
    axes[0, 0].plot(x, target_segment, label='Generated target weight', linewidth=2)
    axes[0, 0].plot(x, output_segment, label='R-DAE output weight', linewidth=1.5)
    style_axis(axes[0, 0], '8A. Weight-domain signal trend', 'Test-sample index', 'Weight (g)')
    axes[0, 0].legend()

    axes[0, 1].plot(x, residual_segment, color='#C62828', linewidth=0.8)
    axes[0, 1].axhline(0.0, color='black', linewidth=0.8)
    style_axis(axes[0, 1], '8B. Residual trend', 'Test-sample index', 'Raw weight minus target (g)')

    rolling = max(31, len(residual_segment) // 30)
    residual_variation = smooth_residual(residual_segment, rolling)
    axes[1, 0].plot(x, residual_variation, color='#EF6C00', linewidth=2)
    style_axis(axes[1, 0], '8C. Smoothed residual variation', 'Test-sample index', 'Residual weight (g)')

    mean_weight = float(np.mean(raw_segment))
    range_weight = float(np.ptp(raw_segment))
    residual_std = float(np.std(residual_segment))
    raw_drift = float(raw_slope * (len(raw_segment) - 1))
    residual_drift = float(residual_slope * (len(residual_segment) - 1))
    drift_threshold = max(0.100, abs(mean_weight) * 0.001)
    degraded = abs(raw_drift) >= drift_threshold or abs(residual_drift) >= drift_threshold

    if degraded:
        drift_direction = 'increased' if raw_drift > 0 else 'decreased'
        verdict = 'DEGRADATION DETECTED'
        reason = (
            f'The raw weight {drift_direction} by {abs(raw_drift):.3f} g '
            f'across the test segment. This exceeds the '
            f'{drift_threshold:.3f} g drift threshold.'
        )
        box_color = '#FFEBEE'
    else:
        verdict = 'NO CLEAR DEGRADATION'
        reason = (
            f'The observed weight change is {abs(raw_drift):.3f} g, below '
            f'the {drift_threshold:.3f} g drift threshold.'
        )
        box_color = '#E8F5E9'

    details = [
        f'Verdict: {verdict}',
        reason,
        f'Raw drift: {raw_drift:+.3f} g total '
        f'(slope {raw_slope:+.6f} g/sample).',
        f'Residual trend: {residual_drift:+.3f} g total '
        f'(slope {residual_slope:+.6f} g/sample).',
        f'Residual variability: {residual_std:.3f} g standard deviation.',
        f'Raw weight range: {range_weight:.3f} g '
        f'(mean {mean_weight:.3f} g).',
        f'R-DAE MAE: {reconstruction["mae_output"]:.3f} g '
        f'(raw MAE: {reconstruction["mae_noisy"]:.3f} g).',
    ]

    axes[1, 1].axis('off')
    axes[1, 1].text(
        0.05,
        0.92,
        '8D. Degradation assessment\n\n' + '\n'.join(details),
        fontsize=12,
        va='top',
        bbox={'facecolor': box_color, 'alpha': 0.95},
    )

    animate_lines(figure, axes[0, 0], axes[0, 0].lines, [x, x, x], [raw_segment, target_segment, output_segment], show)
    animate_lines(figure, axes[0, 1], axes[0, 1].lines[:1], [x], [residual_segment], show)
    animate_lines(figure, axes[1, 0], axes[1, 0].lines[:1], [x], [residual_variation], show)
    show_stage(figure, output_dir, 8, 'weight_degradation_reason', show)


def display_final_summary(adc_file, weight, reconstruction, training, raw_counts, window_counts, output_dir, window_exports, target_trace, conversion_trace, show):
    figure, axis = plt.subplots(figsize=(12, 7))
    axis.axis('off')
    final_text = (
        '9. Final weight-domain pipeline summary\n\n'
        f'Input file: {adc_file.name}\n'
        f'ADC samples: {raw_counts[0] + raw_counts[1] + raw_counts[2]:,}\n'
        f'Mean converted weight: {np.mean(weight):.3f} g\n'
        f'Weight range: {np.ptp(weight):.3f} g\n'
        f'Windows [train, validation, test]: {window_counts}\n'
        f'Training final MSE: {training.train_loss[-1]:.6f}\n'
        f'Validation final MSE: {training.validation_loss[-1]:.6f}\n'
        f'Raw weight vs target MAE: {reconstruction["mae_noisy"]:.3f} g\n'
        f'R-DAE output vs target MAE: {reconstruction["mae_output"]:.3f} g\n\n'
        f'ADC conversion rows: {conversion_trace.name}\n'
        f'31-value target calculation trace: {target_trace.name}\n'
        f'Window-value CSV files: {", ".join(path.name for path in window_exports)}\n'
        f'Batch error trace: training_batch_error_trace.csv\n'
        f'Epoch error trace: training_epoch_error_trace.csv\n'
        'Internal activations: rdae_layer_activations.csv\n'
        'Test predictions: test_window_predictions_all_values.csv\n'
        'Test predictions are recorded for every window and timestep.\n\n'
        'Final output: reconstructed weight in grams, training error, and degradation evidence.\n'
        'The encoder bottleneck is shown as an internal R-DAE activation view; FCM is not used.'
    )
    axis.text(0.05, 0.95, final_text, va='top', fontsize=13, family='monospace')
    return show_stage(figure, output_dir, 9, 'final_weight_summary', show)


def run(adc_file, output_dir, epochs, show, selected_window=0):
    output_dir.mkdir(parents=True, exist_ok=True)
    t, adc_clean, raw_adc = load_adc_file(adc_file)
    raw_weight = adc_to_weight(raw_adc)
    target_weight = generate_weight_target(raw_weight)

    display_adc_conversion(t, raw_adc, raw_weight, adc_file.name, output_dir, show)
    conversion_trace = export_adc_conversion(raw_adc, raw_weight, output_dir)
    target_trace = export_target_trace(raw_weight, target_weight, output_dir)

    scaler, train_input, train_target, val_input, val_target, test_input, test_target, raw_counts, raw_splits = prepare_windows(raw_weight, target_weight)
    np.savetxt(
        output_dir / 'weight_normalization_parameters.csv',
        np.array([[scaler.data_min_[0], scaler.data_max_[0], scaler.data_range_[0], scaler.scale_[0], scaler.min_[0]]]),
        delimiter=',',
        header='weight_min_g,weight_max_g,weight_range_g,multiplier,offset',
        comments='',
    )
    train_weight, train_target_g, val_weight, val_target_g, test_weight, test_target_g = raw_splits
    counts = raw_counts
    window_counts = (len(train_input), len(val_input), len(test_input))

    display_split(t, raw_weight, counts, window_counts, output_dir, show)
    display_target_generation(t, raw_weight, target_weight, output_dir, show)
    window_exports = [
        export_window_values(output_dir, 'train', train_weight, train_target_g, train_input, train_target),
        export_window_values(output_dir, 'validation', val_weight, val_target_g, val_input, val_target),
        export_window_values(output_dir, 'test', test_weight, test_target_g, test_input, test_target),
    ]
    all_splits = (train_input, train_target, val_input, val_target, test_input, test_target, raw_splits)
    display_windows(all_splits, selected_window, scaler, output_dir, show)

    model = build_rdae(WINDOW_SIZE)
    training = LiveTrainingWindow(output_dir, show, scaler, epochs)
    training.fit(model, train_input, train_target, val_input, val_target)

    display_rdae_activations(model, test_input, output_dir, show, selected_window)
    reconstruction = display_weight_reconstruction(
        model, scaler, test_input, test_target, test_weight, test_target_g,
        output_dir, show, selected_window,
    )
    display_degradation_reason(reconstruction, raw_weight, target_weight, output_dir, show)
    display_final_summary(
        adc_file, raw_weight, reconstruction, training, raw_counts,
        window_counts, output_dir, window_exports, target_trace, conversion_trace, show,
    )


def main():
    parser = argparse.ArgumentParser(description='Sequential weight-domain load-cell visualization.')
    parser.add_argument('--file', type=Path, default=DEFAULT_ADC_FILE)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--window-index', type=int, default=0, help='Window to display with every timestep value.')
    parser.add_argument('--no-show', action='store_true')
    args = parser.parse_args()
    run(args.file, args.output_dir, max(1, args.epochs), not args.no_show, args.window_index)


if __name__ == '__main__':
    main()
