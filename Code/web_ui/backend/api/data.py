from flask import Blueprint, request, jsonify
import pandas as pd
import io
import base64
import numpy as np
from datetime import datetime, timedelta
import random

try:
    from structural_break_analyzer.timeseries.preprocessor import TimeSeriesPreprocessor
    PREPROCESSOR_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Could not import preprocessor: {e}")
    PREPROCESSOR_AVAILABLE = False

data_bp = Blueprint('data', __name__)

def generate_mock_timeseries(n_points=200, n_breaks=2):
    """Generate mock time series data with structural breaks."""
    dates = pd.date_range('2020-01-01', periods=n_points, freq='D')
    
    # Create segments with different means/trends
    values = []
    segment_size = n_points // (n_breaks + 1)
    
    for i in range(n_breaks + 1):
        start_idx = i * segment_size
        end_idx = min((i + 1) * segment_size, n_points)
        segment_length = end_idx - start_idx
        
        # Different characteristics per segment
        base_level = 100 + i * 50  # Different levels
        trend = (i - 1) * 0.1  # Different trends
        noise_level = 5 + i * 2  # Different volatility
        
        segment_values = []
        for j in range(segment_length):
            value = base_level + trend * j + np.random.normal(0, noise_level)
            segment_values.append(value)
        
        values.extend(segment_values)
    
    return pd.DataFrame({
        'date': dates[:len(values)],
        'value': values
    })

@data_bp.route('/upload', methods=['POST'])
def upload_file():
    """Real file upload endpoint."""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Check file extension
        if not file.filename.lower().endswith(('.csv', '.xlsx', '.xls')):
            return jsonify({
                'success': False,
                'error': 'Unsupported file format. Please upload CSV or Excel files.'
            }), 400
        
        # Read the actual file
        try:
            if file.filename.lower().endswith('.csv'):
                df = pd.read_csv(file)
            elif file.filename.lower().endswith(('.xlsx', '.xls')):
                df = pd.read_excel(file)
            else:
                return jsonify({
                    'success': False,
                    'error': 'Unsupported file format'
                }), 400
        except Exception as e:
            return jsonify({
                'success': False,
                'error': f'Error reading file: {str(e)}'
            }), 400
        
        # Basic validation
        if df.empty:
            return jsonify({
                'success': False,
                'error': 'Uploaded file is empty'
            }), 400
        
        if len(df) < 10:
            return jsonify({
                'success': False,
                'error': f'Not enough data points ({len(df)}). Need at least 10 points for analysis.'
            }), 400
        
        # Try to identify potential date and value columns
        date_candidates = []
        value_candidates = []
        
        for col in df.columns:
            col_lower = col.lower()
            # Check for date-like columns
            if any(word in col_lower for word in ['date', 'time', 'timestamp', 'day', 'month', 'year']):
                date_candidates.append(col)
            # Check for numeric columns that could be values
            elif df[col].dtype in ['int64', 'float64', 'int32', 'float32']:
                value_candidates.append(col)
        
        # Calculate basic statistics for numeric columns
        numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
        stats_info = {}
        
        for col in numeric_columns[:5]:  # Limit to first 5 numeric columns
            try:
                stats_info[col] = {
                    'min': float(df[col].min()),
                    'max': float(df[col].max()),
                    'mean': float(df[col].mean()),
                    'std': float(df[col].std()) if df[col].std() is not None else 0.0,
                    'missing_count': int(df[col].isnull().sum())
                }
            except Exception:
                continue
        
        # Try to detect date range if we have date candidates
        date_range_info = None
        if date_candidates:
            for date_col in date_candidates:
                try:
                    date_series = pd.to_datetime(df[date_col], errors='coerce')
                    if not date_series.isnull().all():
                        date_range_info = {
                            'column': date_col,
                            'start': date_series.min().isoformat(),
                            'end': date_series.max().isoformat(),
                            'missing_dates': int(date_series.isnull().sum())
                        }
                        break
                except Exception:
                    continue
        
        # Convert DataFrame to base64 CSV for later validation
        csv_buffer = io.StringIO()
        df.to_csv(csv_buffer, index=False)
        csv_data = base64.b64encode(csv_buffer.getvalue().encode()).decode()

        # Basic validation and info
        info = {
            'success': True,
            'filename': file.filename,
            'shape': df.shape,
            'columns': df.columns.tolist(),
            'dtypes': df.dtypes.astype(str).to_dict(),
            'preview': df.head(10).to_dict('records'),
            'missing_values': df.isnull().sum().to_dict(),
            'numeric_columns': numeric_columns,
            'date_candidates': date_candidates,
            'value_candidates': value_candidates,
            'date_range': date_range_info,
            'numeric_stats': stats_info,
            'csv_data': csv_data  # Include CSV data for validation step
        }
        
        return jsonify(info)
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

@data_bp.route('/validate', methods=['POST'])
def validate_columns():
    """Real column validation endpoint."""
    try:
        data = request.get_json()
        csv_data = data.get('csv_data')
        date_col = data.get('date_col')
        value_col = data.get('value_col')
        
        if not csv_data:
            return jsonify({
                'success': False,
                'error': 'No CSV data provided for validation'
            }), 400
        
        # Decode CSV data
        try:
            csv_bytes = base64.b64decode(csv_data)
            df = pd.read_csv(io.StringIO(csv_bytes.decode('utf-8')))
        except Exception as e:
            return jsonify({
                'success': False,
                'error': f'Error decoding CSV data: {str(e)}'
            }), 400
        
        validation_result = {
            'valid': True,
            'warnings': [],
            'errors': [],
            'suggestions': []
        }
        
        # Validate date column
        if date_col not in df.columns:
            validation_result['valid'] = False
            validation_result['errors'].append(f"Date column '{date_col}' not found in data")
        else:
            try:
                date_series = pd.to_datetime(df[date_col], errors='coerce')
                missing_dates = date_series.isnull().sum()
                
                if missing_dates > 0:
                    if missing_dates == len(df):
                        validation_result['valid'] = False
                        validation_result['errors'].append(f"Cannot parse any values in date column '{date_col}' as dates")
                    else:
                        validation_result['warnings'].append(f"{missing_dates} date values could not be parsed and will be skipped")
                
                # Check for reasonable date range
                valid_dates = date_series.dropna()
                if len(valid_dates) > 0:
                    date_range = valid_dates.max() - valid_dates.min()
                    if date_range.days < 1:
                        validation_result['warnings'].append("All dates appear to be from the same day")
                        
            except Exception as e:
                validation_result['valid'] = False
                validation_result['errors'].append(f"Error validating date column: {str(e)}")
        
        # Validate value column
        if value_col not in df.columns:
            validation_result['valid'] = False
            validation_result['errors'].append(f"Value column '{value_col}' not found in data")
        else:
            try:
                value_series = pd.to_numeric(df[value_col], errors='coerce')
                missing_values = value_series.isnull().sum()
                
                if missing_values > 0:
                    if missing_values == len(df):
                        validation_result['valid'] = False
                        validation_result['errors'].append(f"Cannot parse any values in column '{value_col}' as numbers")
                    else:
                        validation_result['warnings'].append(f"{missing_values} values in '{value_col}' could not be parsed as numbers")
                
                # Check for constant values
                valid_values = value_series.dropna()
                if len(valid_values) > 1 and valid_values.std() == 0:
                    validation_result['warnings'].append(f"All values in '{value_col}' are identical - may not be suitable for break analysis")
                
                # Check for extreme outliers
                if len(valid_values) > 10:
                    q1 = valid_values.quantile(0.25)
                    q3 = valid_values.quantile(0.75)
                    iqr = q3 - q1
                    outliers = valid_values[(valid_values < q1 - 3*iqr) | (valid_values > q3 + 3*iqr)]
                    if len(outliers) > 0:
                        validation_result['warnings'].append(f"{len(outliers)} potential extreme outliers detected")
                        
            except Exception as e:
                validation_result['valid'] = False
                validation_result['errors'].append(f"Error validating value column: {str(e)}")
        
        # Add suggestions if validation passed
        if validation_result['valid']:
            validation_result['suggestions'].append(f"Columns '{date_col}' and '{value_col}' look good for analysis")
            
            # Data length suggestions
            if len(df) < 50:
                validation_result['suggestions'].append("Consider using more data points for more reliable break detection")
            elif len(df) > 1000:
                validation_result['suggestions'].append("Large dataset - analysis may take longer but will be more robust")
        
        return jsonify(validation_result)
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

@data_bp.route('/sample', methods=['GET'])
def get_sample_data():
    """Generate sample data for testing."""
    try:
        n_points = request.args.get('points', 200, type=int)
        n_breaks = request.args.get('breaks', 2, type=int)
        
        df = generate_mock_timeseries(n_points, n_breaks)
        
        # Convert to base64 for frontend
        csv_buffer = io.StringIO()
        df.to_csv(csv_buffer, index=False)
        csv_data = base64.b64encode(csv_buffer.getvalue().encode()).decode()
        
        return jsonify({
            'success': True,
            'csv_data': csv_data,
            'info': {
                'shape': df.shape,
                'columns': df.columns.tolist(),
                'preview': df.head(5).to_dict('records')
            }
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

