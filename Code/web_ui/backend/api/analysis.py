from flask import Blueprint, request, jsonify
import pandas as pd
import io
import base64
import numpy as np
import tempfile
import os
from datetime import datetime, timedelta
from werkzeug.utils import secure_filename
import logging

try:
    from structural_break_analyzer import (
        StructuralBreakAnalyzer,
        TimeSeriesAnalyzer
    )
    from structural_break_analyzer.llm_explainer import LLMExplainer
    ANALYZER_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Could not import structural_break_analyzer: {e}")
    ANALYZER_AVAILABLE = False

analysis_bp = Blueprint('analysis', __name__)

# Module logger (keeps root logger untouched)
logger = logging.getLogger(__name__)
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter('[%(asctime)s] %(levelname)s in %(name)s: %(message)s'))
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)

def convert_break_to_dict(break_point, index):
    """Convert BreakPoint object to dictionary for API response."""
    return {
        'index': int(break_point.index),
        'date': break_point.date.isoformat() if hasattr(break_point.date, 'strftime') else str(break_point.date),
        'confidence': float(break_point.confidence),
        'magnitude': float(break_point.magnitude),
        'direction': break_point.direction,
        'statistics': break_point.statistics or {}
    }

def safe_analyze_data(df, method, value_col, date_col, parameters, explain=False, llm_config=None, data_description=None, enable_rag=False, rag_documents=None):
    """Safely analyze data with real structural break analyzer."""
    try:
        # Initialize analyzer
        analyzer = StructuralBreakAnalyzer()

        # Pass parameters through to the detector (use types as provided)
        detector_params = parameters or {}

        # Run break detection
        result = analyzer.detect(
            data=df,
            value_col=value_col,
            date_col=date_col,
            method=method,
            **detector_params
        )
        
        explanations = None
        llm_error = None
        ts_llm = None
        
        # Prepare LLM explainer if requested
        llm_explainer = None
        if explain and llm_config:
            try:
                provider = llm_config.get('provider', 'openai')
                api_key = llm_config.get('api_key')
                logger.info("LLM requested: provider=%s, explain=%s, RAG=%s, rag_docs=%s", provider, explain, enable_rag, bool(rag_documents))
                
                if provider == 'azure':
                    llm_explainer = LLMExplainer(
                        provider="azure",
                        azure_endpoint=llm_config.get('azure_endpoint'),
                        api_key=api_key,
                        deployment_name=llm_config.get('deployment_name')
                    )
                elif provider == 'openai':
                    llm_explainer = LLMExplainer(
                        provider="openai",
                        api_key=api_key
                    )
                else:
                    # Generic approach for other providers
                    llm_explainer = LLMExplainer(
                        provider=provider,
                        api_key=api_key,
                        **{k: v for k, v in llm_config.items() if k not in ['provider', 'api_key']}
                    )
            except Exception as e:
                logger.exception("LLM provider init failed: %s", e)
                llm_error = {'message': str(e), 'provider': llm_config.get('provider', 'unknown'), 'type': 'llm_init_error'}

        # Time series LLM explanation (if explainer available) - using same approach as notebook
        if llm_explainer:
            try:
                # Use the TS result we already computed (reuse ts_context computation)
                ts_analyzer_tmp = TimeSeriesAnalyzer()
                ts_result_tmp = ts_analyzer_tmp.analyze(df, value_col=value_col, date_col=date_col)
                # Probe critical features that the LLM path compares to numeric thresholds
                f = ts_result_tmp.features
                def _is_none_or_nan(x):
                    try:
                        return x is None or (isinstance(x, float) and np.isnan(x))
                    except Exception:
                        return False
                feature_probe = {
                    'trend_strength': f.trend_strength,
                    'trend_slope': f.trend_slope,
                    'trend_r2': f.trend_r2,
                    'seasonal_strength': f.seasonal_strength,
                    'volatility_mean': getattr(f, 'volatility_mean', None),
                    'volatility_clustering': getattr(f, 'volatility_clustering', None),
                    'hurst_exponent': getattr(f, 'hurst_exponent', None),
                    'hurst_rs': getattr(f, 'hurst_rs', None),
                    'hurst_dfa': getattr(f, 'hurst_dfa', None),
                    'ljung_box_pvalue': getattr(f, 'ljung_box_pvalue', None),
                    'weekend_vs_weekday_delta': getattr(f, 'weekend_vs_weekday_delta', None),
                    'arch_lm_pvalue': getattr(f, 'arch_lm_pvalue', None),
                }
                null_flags = {k: _is_none_or_nan(v) for k, v in feature_probe.items()}
                logger.info("TS features probe before LLM: %s | null_flags=%s", feature_probe, null_flags)

                # Additional probe: nonlinearity test p-values that the explainer thresholds
                bds_p = f.bds_test.get('pvalue', None) if getattr(f, 'bds_test', None) else None
                ml_p = f.mcleod_li_test.get('pvalue', None) if getattr(f, 'mcleod_li_test', None) else None
                tv_p = f.terasvirta_test.get('pvalue', None) if getattr(f, 'terasvirta_test', None) else None
                logger.info("Nonlinearity p-values before LLM: BDS=%s, McLeod-Li=%s, Terasvirta=%s", bds_p, ml_p, tv_p)
                
                # Call explainer exactly like in the notebook
                explained_ts = llm_explainer.explain_timeseries(ts_result_tmp, data_description=data_description or "uploaded time series data", detail_level="detailed")
                ts_llm = {
                    'explanation': explained_ts.explanation,
                    'insights': explained_ts.insights
                }
            except Exception as e:
                logger.exception("TS LLM explanation failed: %s", e)
                ts_llm = {
                    'explanation': f"Error generating explanation: {str(e)}",
                    'insights': [f"LLM explanation failed: {str(e)}"]
                }
                if not llm_error:
                    llm_error = {'message': str(e), 'provider': llm_config.get('provider', 'unknown'), 'type': 'llm_ts_explanation_error'}

        # Break explanations (optionally with RAG)
        if llm_explainer and result.breaks:
            try:
                if enable_rag and rag_documents:
                    try:
                        # Enable RAG with proper parameters
                        llm_explainer.enable_rag(cache_dir=".web_ui_rag_cache", embedding_model='all-MiniLM-L6-v2')
                        document_paths = []
                        for doc in rag_documents:
                            if 'path' in doc:
                                document_paths.append(doc['path'])
                        if document_paths:
                            llm_explainer.add_documents(document_paths)
                    except Exception as rag_error:
                        print(f"RAG setup failed, continuing without RAG: {rag_error}")

                explained_result = llm_explainer.explain_breaks(result, data_description=data_description or "uploaded time series data", use_rag=enable_rag and bool(rag_documents))
                explanations = explained_result.break_explanations
            except Exception as e:
                logger.exception("Break LLM explanation failed: %s", e)
                if not llm_error:
                    llm_error = {'message': str(e), 'provider': llm_config.get('provider', 'unknown'), 'type': 'llm_break_explanation_error'}
        
        return result, explanations, ts_llm, llm_error
        
    except Exception as e:
        logger.exception("safe_analyze_data failed: %s", e)
        raise Exception(f"Analysis failed: {str(e)}")

@analysis_bp.route('/analyze', methods=['POST'])
def analyze_data():
    """Real analysis endpoint using structural break analyzer."""
    try:
        data = request.get_json()
        
        # Extract parameters
        csv_data = data.get('csv_data')
        method = data.get('method', 'auto')
        value_col = data.get('value_col', 'value')
        date_col = data.get('date_col', 'date')
        explain = data.get('explain', False)
        parameters = data.get('parameters', {})
        llm_config = data.get('llm_config')
        data_description = data.get('data_description', 'uploaded time series data')
        enable_rag = data.get('enable_rag', False)
        rag_documents = data.get('rag_documents', [])
        
        # Decode CSV data
        if csv_data:
            csv_bytes = base64.b64decode(csv_data)
            df = pd.read_csv(io.StringIO(csv_bytes.decode('utf-8')))
            try:
                logger.info("Incoming DataFrame shape=%s, columns=%s", df.shape, df.columns.tolist())
            except Exception:
                pass
        else:
            return jsonify({
                'success': False,
                'error': 'No CSV data provided',
                'error_type': 'missing_data'
            }), 400
        
        # Validate columns exist
        if value_col not in df.columns:
            return jsonify({
                'success': False,
                'error': f"Column '{value_col}' not found in data. Available columns: {df.columns.tolist()}",
                'error_type': 'invalid_column'
            }), 400
            
        if date_col not in df.columns:
            return jsonify({
                'success': False,
                'error': f"Column '{date_col}' not found in data. Available columns: {df.columns.tolist()}",
                'error_type': 'invalid_column'
            }), 400
        
        # Check if analyzer is available
        if not ANALYZER_AVAILABLE:
            return jsonify({
                'success': False,
                'error': 'Structural break analyzer package not available',
                'error_type': 'analyzer_unavailable'
            }), 500
        
        # Convert date column to datetime if needed
        try:
            df[date_col] = pd.to_datetime(df[date_col])
            # Log basic dtype/preview for value column without mutating
            try:
                val_dtype = str(df[value_col].dtype)
                sample_vals = df[value_col].head(5).tolist()
                missing_rate = float(pd.isna(df[value_col]).mean())
                logger.info("Value column dtype=%s, missing_rate=%.3f, head=%s", val_dtype, missing_rate, sample_vals)
            except Exception:
                pass
        except Exception as e:
            return jsonify({
                'success': False,
                'error': f"Could not parse dates in column '{date_col}': {str(e)}",
                'error_type': 'date_parsing_error'
            }), 400
        
        # Run analysis
        start_time = datetime.now()
        ts_llm = None
        logger.info("Starting analysis: method=%s, explain=%s, params=%s", method, explain, parameters)
        _out = safe_analyze_data(df, method, value_col, date_col, parameters, explain, llm_config, data_description, enable_rag, rag_documents)
        # Backward-compatible unpacking: accept 3 or 4 return values
        if isinstance(_out, tuple):
            if len(_out) == 4:
                result, explanations, ts_llm, llm_error = _out
            elif len(_out) == 3:
                result, explanations, llm_error = _out
            else:
                raise Exception(f"Unexpected return arity from analyze: {len(_out)}")
        else:
            raise Exception("Unexpected return type from analyze")
        end_time = datetime.now()
        execution_time = (end_time - start_time).total_seconds()
        
        # Convert breaks to dictionary format
        breaks = [convert_break_to_dict(bp, i) for i, bp in enumerate(result.breaks)]
        logger.info("Detected %d breaks; first break dict=%s", len(breaks), breaks[0] if breaks else None)
        
        # Generate summary
        summary = f"Analysis completed using {method} method. Detected {len(breaks)} structural break(s) in the time series."
        if breaks:
            summary += f" The most significant break occurred at index {breaks[0]['index']} with {breaks[0]['confidence']:.1%} confidence."
        
        # Optional: Run time series analysis for broader context (summary only to keep JSON-safe)
        ts_context = None
        try:
            ts_analyzer = TimeSeriesAnalyzer()
            ts_result = ts_analyzer.analyze(df, value_col=value_col, date_col=date_col)
            ts_context = {
                'summary': ts_result.summary()
            }
        except Exception:
            ts_context = None

        # Prepare response
        response_data = {
            'success': True,
            'result': {
                'n_breaks': len(breaks),
                'method': result.method,
                'parameters_used': parameters,
                'breaks': breaks,
                'explanations': explanations,
                'llm_error': llm_error,
                'summary': summary,
                'metadata': {
                    'analysis_timestamp': end_time.isoformat(),
                    'data_points': len(df),
                    'date_range': {
                        'start': df[date_col].min().isoformat() if pd.notna(df[date_col].min()) else None,
                        'end': df[date_col].max().isoformat() if pd.notna(df[date_col].max()) else None
                    },
                    'performance': {
                        'execution_time_seconds': round(execution_time, 2)
                    },
                    'timeseries': ts_context,
                    'timeseries_llm': ts_llm,
                    'analyzer_version': '2.0'
                }
            }
        }
        
        return jsonify(response_data)
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e),
            'error_type': 'analysis_error'
        }), 400

@analysis_bp.route('/methods', methods=['GET'])
def get_available_methods():
    """Return available detection methods and their parameters."""
    return jsonify({
        'methods': {
            'ensemble': {
                'name': 'Ensemble (Robust Consensus)',
                'description': 'Combines 10 methods; reports breaks agreed by multiple detectors',
                'parameters': {
                    'min_votes': {
                        'type': 'int', 'default': 5, 'min': 2, 'max': 10,
                        'description': 'Minimum detectors that must agree'
                    }
                },
                'recommended_for': 'High-stakes, default choice'
            },
            'auto': {
                'name': 'Auto Selection',
                'description': 'Selects a method based on data characteristics',
                'parameters': {},
                'recommended_for': 'General use when unsure'
            },
            'bai_perron': {
                'name': 'Bai-Perron',
                'description': 'Multiple structural breaks via regression F-tests',
                'parameters': {
                    'max_breaks': {'type': 'int', 'default': 5, 'min': 1, 'max': 10, 'description': 'Max number of breaks'},
                    'min_segment_size': {'type': 'int', 'default': 0, 'min': 0, 'max': 1000, 'description': 'Minimum observations per segment (0=auto)'},
                    'significance_level': {'type': 'float', 'default': 0.05, 'min': 0.001, 'max': 0.2, 'description': 'Significance level'},
                    'h': {'type': 'float', 'default': 0.15, 'min': 0.05, 'max': 0.45, 'description': 'Trimming fraction'}
                },
                'recommended_for': 'Economic/financial series with shift in trend/mean'
            },
            'pelt': {
                'name': 'PELT',
                'description': 'Exact linear-time changepoint detection (ruptures)',
                'parameters': {
                    'model': {'type': 'select', 'options': ['l2','l1','rbf','linear','normal','ar'], 'default': 'l2', 'description': 'Cost model'},
                    'penalty': {'type': 'float', 'default': None, 'min': 0.0, 'max': 1e6, 'description': 'Penalty (empty = auto)'},
                    'n_bkps': {'type': 'int', 'default': None, 'min': 1, 'max': 50, 'description': 'Number of breaks (overrides penalty)'},
                    'min_size': {'type': 'int', 'default': None, 'min': 2, 'max': 1000, 'description': 'Minimum segment size'},
                    'jump': {'type': 'int', 'default': 1, 'min': 1, 'max': 50, 'description': 'Subsampling interval'}
                },
                'recommended_for': 'General purpose'
            },
            'binary_segmentation': {
                'name': 'Binary Segmentation',
                'description': 'Greedy recursive split using ruptures',
                'parameters': {
                    'model': {'type': 'select', 'options': ['l2','l1','rbf','linear','normal','ar'], 'default': 'l2'},
                    'n_bkps': {'type': 'int', 'default': None, 'min': 1, 'max': 50},
                    'penalty': {'type': 'float', 'default': None, 'min': 0.0, 'max': 1e6},
                    'jump': {'type': 'int', 'default': 5, 'min': 1, 'max': 50},
                    'min_size': {'type': 'int', 'default': 2, 'min': 2, 'max': 1000}
                },
                'recommended_for': 'Large datasets, quick scans'
            },
            'dynamic_programming': {
                'name': 'Dynamic Programming',
                'description': 'Optimal partitioning via ruptures Dynp',
                'parameters': {
                    'model': {'type': 'select', 'options': ['l2','l1','rbf','linear','normal','ar'], 'default': 'l2'},
                    'n_bkps': {'type': 'int', 'default': None, 'min': 1, 'max': 30},
                    'penalty': {'type': 'float', 'default': None, 'min': 0.0, 'max': 1e6},
                    'jump': {'type': 'int', 'default': 1, 'min': 1, 'max': 50},
                    'min_size': {'type': 'int', 'default': 2, 'min': 2, 'max': 1000}
                },
                'recommended_for': 'Exact segmentation on moderate data'
            },
            'cusum': {
                'name': 'CUSUM',
                'description': 'OLS residual CUSUM test (statsmodels)',
                'parameters': {
                    'significance_level': {'type': 'float', 'default': 0.05, 'min': 0.001, 'max': 0.2},
                    'trend': {'type': 'select', 'options': ['n','c','ct'], 'default': 'c'},
                    'use_recursive': {'type': 'boolean', 'default': False, 'description': 'Recursive CUSUM for multiple breaks'}
                },
                'recommended_for': 'Single dominant shift; QA monitoring'
            },
            'chow_test': {
                'name': 'Chow Test',
                'description': 'F-test for structural break at unknown point(s)',
                'parameters': {
                    'significance_level': {'type': 'float', 'default': 0.05, 'min': 0.001, 'max': 0.2},
                    'trend': {'type': 'select', 'options': ['n','c','ct'], 'default': 'ct'},
                    'search_method': {'type': 'select', 'options': ['grid','sequential'], 'default': 'grid'},
                    'min_segment_size': {'type': 'int', 'default': 0, 'min': 0, 'max': 1000},
                    'test_multiple_points': {'type': 'boolean', 'default': True}
                },
                'recommended_for': 'Parametric regime-shift testing'
            },
            'zivot_andrews': {
                'name': 'Zivot-Andrews',
                'description': 'Unit-root break test (arch)',
                'parameters': {
                    'trend': {'type': 'select', 'options': ['c','ct','t'], 'default': 'c'},
                    'lags': {'type': 'int', 'default': None, 'min': 0, 'max': 24}
                },
                'recommended_for': 'Econometrics: stationarity with break'
            },
            'mosum': {
                'name': 'MOSUM',
                'description': 'Moving-sum statistic detection',
                'parameters': {
                    'window': {'type': 'int', 'default': None, 'min': 5, 'max': 500},
                    'n_bkps': {'type': 'int', 'default': None, 'min': 1, 'max': 50},
                    'penalty': {'type': 'float', 'default': None, 'min': 0.0, 'max': 1e6}
                },
                'recommended_for': 'Multiple mean shifts, efficient'
            },
            'wild_binary_segmentation': {
                'name': 'Wild Binary Segmentation',
                'description': 'Random-interval binary segmentation',
                'parameters': {
                    'width': {'type': 'float', 'default': 0.05, 'min': 0.01, 'max': 0.5},
                    'n_bkps': {'type': 'int', 'default': None, 'min': 1, 'max': 50},
                    'penalty': {'type': 'float', 'default': None, 'min': 0.0, 'max': 1e6}
                },
                'recommended_for': 'Noisy series, many breaks'
            },
            'prophet': {
                'name': 'Prophet Changepoints',
                'description': 'Facebook Prophet trend changepoints',
                'parameters': {
                    'n_changepoints': {'type': 'int', 'default': 25, 'min': 1, 'max': 100},
                    'changepoint_range': {'type': 'float', 'default': 0.8, 'min': 0.1, 'max': 0.95},
                    'changepoint_prior_scale': {'type': 'float', 'default': 0.02, 'min': 0.001, 'max': 1.0}
                },
                'recommended_for': 'Business TS with trends'
            }
        }
    })

@analysis_bp.route('/preprocess', methods=['POST'])
def preprocess_data():
    """Mock data preprocessing endpoint."""
    try:
        data = request.get_json()
        csv_data = data.get('csv_data')
        options = data.get('options', {})
        
        # Simulate preprocessing
        time.sleep(0.5)
        
        preprocessing_result = {
            'success': True,
            'applied_operations': [],
            'statistics': {
                'original_length': random.randint(180, 220),
                'final_length': random.randint(180, 220),
                'missing_values_filled': random.randint(0, 5),
                'outliers_removed': random.randint(0, 3)
            },
            'recommendations': []
        }
        
        if options.get('handle_missing', True):
            preprocessing_result['applied_operations'].append('Missing value interpolation')
        
        if options.get('remove_outliers', False):
            preprocessing_result['applied_operations'].append('Outlier detection and removal')
            
        if options.get('normalize', False):
            preprocessing_result['applied_operations'].append('Data normalization')
        
        # Add recommendations
        if random.random() < 0.4:
            preprocessing_result['recommendations'].append('Consider log transformation for better stationarity')
        
        if random.random() < 0.3:
            preprocessing_result['recommendations'].append('Data shows strong seasonality - consider deseasonalization')
        
        return jsonify(preprocessing_result)
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

@analysis_bp.route('/upload-documents', methods=['POST'])
def upload_documents():
    """Handle RAG document uploads."""
    try:
        if 'documents' not in request.files:
            return jsonify({
                'success': False,
                'error': 'No documents provided'
            }), 400
        
        files = request.files.getlist('documents')
        uploaded_files = []
        temp_dir = tempfile.gettempdir()
        
        for file in files:
            if file.filename == '':
                continue
                
            filename = secure_filename(file.filename)
            file_path = os.path.join(temp_dir, f"rag_{datetime.now().timestamp()}_{filename}")
            file.save(file_path)
            
            uploaded_files.append({
                'name': filename,
                'path': file_path,
                'size': os.path.getsize(file_path)
            })
        
        return jsonify({
            'success': True,
            'uploaded_files': uploaded_files,
            'message': f'Successfully uploaded {len(uploaded_files)} documents'
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400
