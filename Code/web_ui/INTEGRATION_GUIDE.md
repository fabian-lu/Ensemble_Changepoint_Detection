# Integration Guide: Connecting Web UI to Structural Break Analyzer Package

This guide explains how to integrate the web UI with your actual Structural Break Analyzer Python package.

## 🔄 Current State: Mock Mode

The web UI currently runs in **mock mode** with simulated data and analysis results. This allows:
- Frontend development without backend dependencies
- UI/UX testing and refinement
- Demonstration of complete workflow
- Independent development cycles

## 🎯 Integration Steps

### 1. Update Backend Dependencies

Add your package to `backend/requirements.txt`:

```txt
Flask==2.3.3
Flask-CORS==4.0.0
pandas==2.1.1
numpy==1.24.3
structural-break-analyzer>=0.1.0  # Add your package
```

### 2. Replace Mock Analysis Logic

Update `backend/api/analysis.py`:

```python
# Replace the mock imports with real ones
from structural_break_analyzer import StructuralBreakAnalyzer
from structural_break_analyzer.detection import (
    BaiPerronDetector, 
    PeltDetector, 
    CUSUMDetector
)

@analysis_bp.route('/analyze', methods=['POST'])
def analyze_data():
    try:
        data = request.get_json()
        
        # Extract parameters (same as before)
        csv_data = data.get('csv_data')
        method = data.get('method', 'auto')
        value_col = data.get('value_col', 'value')
        date_col = data.get('date_col', 'date')
        explain = data.get('explain', False)
        parameters = data.get('parameters', {})
        
        # Decode CSV data (same as before)
        csv_bytes = base64.b64decode(csv_data)
        df = pd.read_csv(io.StringIO(csv_bytes.decode('utf-8')))
        
        # REAL IMPLEMENTATION - Replace mock logic
        if explain and data.get('llm_config'):
            llm_config = data.get('llm_config')
            analyzer = StructuralBreakAnalyzer(
                llm_provider=llm_config.get('provider', 'openai'),
                api_key=llm_config.get('api_key'),
                **llm_config.get('extra_params', {})
            )
        else:
            analyzer = StructuralBreakAnalyzer()
        
        # Run real analysis
        result = analyzer.analyze(
            df, 
            method=method,
            value_col=value_col,
            date_col=date_col,
            explain=explain,
            **parameters  # Pass method-specific parameters
        )
        
        # Convert real result to API format
        response_data = {
            'success': True,
            'result': {
                'n_breaks': result.n_breaks,
                'method': result.detection_result.method,
                'breaks': [
                    {
                        'index': bp.index,
                        'date': bp.date.isoformat() if bp.date else None,
                        'confidence': bp.confidence,
                        'statistics': bp.statistics
                    }
                    for bp in result.breaks
                ],
                'explanations': result.explanations,
                'summary': result.summary,
                'metadata': result.metadata
            }
        }
        
        return jsonify(response_data)
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e),
            'error_type': 'analysis_error'
        }), 400
```

### 3. Update Method Configuration

Replace the mock methods in `get_available_methods()`:

```python
@analysis_bp.route('/methods', methods=['GET'])
def get_available_methods():
    """Return real available detection methods."""
    
    # Import your actual detector classes
    from structural_break_analyzer.detection import (
        BaiPerronDetector,
        PeltDetector,
        CUSUMDetector,
        # ... other detectors
    )
    
    # Build methods dict from actual detector capabilities
    methods = {}
    
    # Auto method
    methods['auto'] = {
        'name': 'Auto Selection',
        'description': 'Automatically choose best method based on data',
        'parameters': {},
        'recommended_for': 'General use'
    }
    
    # Bai-Perron
    bp_detector = BaiPerronDetector()
    methods['bai_perron'] = {
        'name': 'Bai-Perron Test',
        'description': bp_detector.__doc__ or 'Statistical test for structural breaks',
        'parameters': {
            # Extract from detector's actual parameters
            'max_breaks': {
                'type': 'int',
                'default': 5,
                'min': 1,
                'max': 10,
                'description': 'Maximum number of breaks to detect'
            }
            # Add other parameters based on your implementation
        },
        'recommended_for': 'Economic time series'
    }
    
    # Continue for other methods...
    
    return jsonify({'methods': methods})
```

### 4. Handle Real File Uploads

Update `backend/api/data.py` for real file processing:

```python
@data_bp.route('/upload', methods=['POST'])
def upload_file():
    """Handle real file uploads."""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Read actual file
        if file.filename.endswith('.csv'):
            df = pd.read_csv(file)
        elif file.filename.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(file)
        else:
            return jsonify({'error': 'Unsupported file format'}), 400
        
        # Validate data
        if df.empty:
            return jsonify({'error': 'File is empty'}), 400
        
        # Convert to base64 for frontend
        csv_buffer = io.StringIO()
        df.to_csv(csv_buffer, index=False)
        csv_data = base64.b64encode(csv_buffer.getvalue().encode()).decode()
        
        # Return real file info
        info = {
            'success': True,
            'filename': file.filename,
            'shape': df.shape,
            'columns': df.columns.tolist(),
            'dtypes': df.dtypes.astype(str).to_dict(),
            'preview': df.head(10).to_dict('records'),
            'missing_values': df.isnull().sum().to_dict(),
            'csv_data': csv_data,  # Include for analysis
            'date_range': {
                'start': None,  # Will be set after column validation
                'end': None
            },
            'value_stats': {}  # Will be set after column validation
        }
        
        return jsonify(info)
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400
```

### 5. Add Real Data Validation

```python
@data_bp.route('/validate', methods=['POST'])
def validate_columns():
    """Real column validation using your package's validation logic."""
    try:
        data = request.get_json()
        csv_data = data.get('csv_data')
        date_col = data.get('date_col')
        value_col = data.get('value_col')
        
        # Decode data
        csv_bytes = base64.b64decode(csv_data)
        df = pd.read_csv(io.StringIO(csv_bytes.decode('utf-8')))
        
        validation_result = {
            'valid': True,
            'warnings': [],
            'errors': []
        }
        
        # Use your package's validation logic
        from structural_break_analyzer.timeseries import validate_timeseries
        
        try:
            # Assuming your package has validation functions
            validation_info = validate_timeseries(
                df, 
                date_col=date_col, 
                value_col=value_col
            )
            
            validation_result.update(validation_info)
            
        except Exception as validation_error:
            validation_result['valid'] = False
            validation_result['errors'].append(str(validation_error))
        
        return jsonify(validation_result)
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400
```

## 🔑 LLM Integration

### Environment Variables

Create `.env` file in the backend directory:

```env
# OpenAI
OPENAI_API_KEY=your_openai_key_here

# Azure OpenAI
AZURE_OPENAI_ENDPOINT=https://your-endpoint.openai.azure.com/
AZURE_OPENAI_API_KEY=your_azure_key_here
AZURE_OPENAI_DEPLOYMENT_NAME=your_deployment_name

# Anthropic
ANTHROPIC_API_KEY=your_anthropic_key_here

# Google
GOOGLE_API_KEY=your_google_key_here
```

### Frontend LLM Configuration

Update the frontend to collect LLM configuration from users:

```javascript
// In AnalysisConfig.jsx, add LLM provider selection
const [llmProvider, setLlmProvider] = useState('openai');
const [apiKey, setApiKey] = useState('');

// Include in analysis config
const analysisConfig = {
    // ... existing config
    llm_config: enableLLM ? {
        provider: llmProvider,
        api_key: apiKey,
        // Add other provider-specific settings
    } : null
};
```

## 🧪 Testing Integration

### 1. Unit Tests

Create tests for the integrated endpoints:

```python
# backend/tests/test_integration.py
import pytest
from app import create_app

def test_real_analysis():
    app = create_app()
    client = app.test_client()
    
    # Test with real sample data
    response = client.post('/api/analysis/analyze', json={
        'csv_data': 'base64_encoded_real_data',
        'method': 'bai_perron',
        'value_col': 'value',
        'date_col': 'date'
    })
    
    assert response.status_code == 200
    data = response.get_json()
    assert data['success'] == True
    assert 'breaks' in data['result']
```

### 2. End-to-End Testing

1. Upload real time series data
2. Verify column detection works
3. Test each detection method
4. Validate results format
5. Test LLM explanations (if configured)

## 🚀 Deployment Considerations

### 1. Environment Setup

```bash
# Production environment
pip install structural-break-analyzer[all]  # Include all optional dependencies
pip install gunicorn  # Production WSGI server
```

### 2. Configuration Management

```python
# backend/config.py
import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'dev-secret-key'
    
    # LLM Configuration
    OPENAI_API_KEY = os.environ.get('OPENAI_API_KEY')
    AZURE_OPENAI_ENDPOINT = os.environ.get('AZURE_OPENAI_ENDPOINT')
    AZURE_OPENAI_API_KEY = os.environ.get('AZURE_OPENAI_API_KEY')
    
    # File Upload Limits
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max file size
    
    # Analysis Limits
    MAX_DATA_POINTS = 10000  # Prevent memory issues
```

### 3. Error Handling

Add comprehensive error handling for production:

```python
@analysis_bp.errorhandler(Exception)
def handle_analysis_error(error):
    """Handle analysis errors gracefully."""
    
    # Log the error
    app.logger.error(f"Analysis error: {str(error)}")
    
    # Return user-friendly error
    if isinstance(error, ValueError):
        return jsonify({
            'success': False,
            'error': 'Invalid data or parameters',
            'details': str(error)
        }), 400
    elif isinstance(error, MemoryError):
        return jsonify({
            'success': False,
            'error': 'Dataset too large for analysis'
        }), 413
    else:
        return jsonify({
            'success': False,
            'error': 'Analysis failed',
            'details': 'Please check your data and try again'
        }), 500
```

## 📋 Migration Checklist

- [ ] Install structural-break-analyzer package
- [ ] Replace mock analysis logic
- [ ] Update method configuration
- [ ] Implement real file upload handling
- [ ] Add data validation
- [ ] Configure LLM providers
- [ ] Set up environment variables
- [ ] Add error handling
- [ ] Create integration tests
- [ ] Update documentation
- [ ] Test end-to-end workflow
- [ ] Deploy and monitor

## 🔍 Debugging Tips

1. **Enable debug logging** in Flask for detailed error information
2. **Use browser dev tools** to inspect API requests/responses
3. **Test API endpoints directly** with curl or Postman
4. **Validate data formats** between frontend and backend
5. **Check package versions** for compatibility issues

## 📞 Support

If you encounter issues during integration:

1. Check the main package documentation
2. Verify API compatibility between versions
3. Test with minimal examples first
4. Use the troubleshooting section in the main README

