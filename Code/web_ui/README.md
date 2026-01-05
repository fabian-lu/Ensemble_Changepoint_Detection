# Structural Break Analyzer - Web UI

A modern web interface for the Structural Break Analyzer Python package, built with React and Flask.

## 🚀 Features

- **Interactive Data Upload**: Drag-and-drop CSV/Excel file upload with data preview
- **Smart Column Detection**: Automatic detection of date and value columns
- **Multiple Detection Methods**: Support for Bai-Perron, PELT, CUSUM, and ensemble methods
- **Real-time Visualization**: Interactive time series charts with detected breakpoints
- **AI-Powered Explanations**: Optional LLM integration for human-readable break explanations
- **Responsive Design**: Works seamlessly on desktop and mobile devices
- **Export Capabilities**: Download analysis results in JSON format

## 📁 Project Structure

```
web_ui/
├── backend/                 # Flask API server
│   ├── api/
│   │   ├── analysis.py     # Analysis endpoints
│   │   └── data.py         # Data upload/validation endpoints
│   ├── app.py              # Main Flask application
│   └── requirements.txt    # Backend dependencies
├── frontend/               # React application
│   ├── src/
│   │   ├── components/     # React components
│   │   ├── services/       # API client
│   │   └── App.jsx         # Main application
│   ├── package.json
│   └── public/
└── README.md              # This file
```

## 🛠️ Setup Instructions

### Prerequisites

- Python 3.8+
- Node.js 18+
- npm or pnpm

### Backend Setup

1. Navigate to the backend directory:
   ```bash
   cd web_ui/backend
   ```

2. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Start the Flask development server:
   ```bash
   python app.py
   ```

   The API will be available at `http://localhost:5001`

### Frontend Setup

1. Navigate to the frontend directory:
   ```bash
   cd web_ui/frontend
   ```

2. Install Node.js dependencies:
   ```bash
   pnpm install
   # or
   npm install
   ```

3. Start the React development server:
   ```bash
   pnpm run dev --host
   # or
   npm run dev -- --host
   ```

   The web interface will be available at `http://localhost:5173`

## 🔧 Configuration

### Backend Configuration

The Flask backend runs on port 5001 by default. To change this:

1. Edit `backend/app.py`:
   ```python
   app.run(debug=True, host='0.0.0.0', port=YOUR_PORT)
   ```

2. Update the frontend API configuration in `frontend/src/services/api.js`:
   ```javascript
   const API_BASE_URL = 'http://localhost:YOUR_PORT/api';
   ```

### Mock Mode

The current implementation runs in **mock mode**, generating realistic sample data and analysis results for development and demonstration purposes. This allows frontend development to proceed independently of the actual Python package implementation.

## 📊 API Endpoints

### Data Endpoints

- `POST /api/data/upload` - Upload CSV/Excel files
- `POST /api/data/validate` - Validate column selection
- `GET /api/data/sample` - Generate sample data

### Analysis Endpoints

- `POST /api/analysis/analyze` - Run structural break analysis
- `GET /api/analysis/methods` - Get available detection methods
- `POST /api/analysis/preprocess` - Preprocess data

### Utility Endpoints

- `GET /api/health` - Health check

## 🎯 Usage Workflow

1. **Upload Data**: Drag and drop a CSV/Excel file or use sample data
2. **Select Columns**: Choose which columns contain dates and values
3. **Configure Analysis**: Select detection method and adjust parameters
4. **View Results**: Explore interactive visualizations and AI explanations

## 🔌 Integration with Python Package

To integrate with the actual Structural Break Analyzer package:

1. Replace mock implementations in `backend/api/analysis.py` with real package calls:
   ```python
   from structural_break_analyzer import StructuralBreakAnalyzer
   
   # Replace mock analysis with:
   analyzer = StructuralBreakAnalyzer()
   result = analyzer.analyze(df, method=method, ...)
   ```

2. Update data processing in `backend/api/data.py` to handle real file uploads

3. Configure LLM providers for explanations (requires API keys)

## 🚀 Deployment

### Development Deployment

Both servers can run simultaneously for development:

```bash
# Terminal 1 - Backend
cd backend && python app.py

# Terminal 2 - Frontend  
cd frontend && pnpm run dev --host
```

### Production Deployment

1. **Build the frontend**:
   ```bash
   cd frontend && pnpm run build
   ```

2. **Serve static files through Flask** (recommended):
   - Copy `frontend/dist/` contents to `backend/static/`
   - Update Flask to serve static files

3. **Use a production WSGI server**:
   ```bash
   pip install gunicorn
   gunicorn -w 4 -b 0.0.0.0:5001 app:app
   ```

## 🛠️ Development

### Adding New Components

1. Create component in `frontend/src/components/`
2. Import and use in `App.jsx`
3. Follow existing patterns for API integration

### Adding New API Endpoints

1. Add endpoint to appropriate file in `backend/api/`
2. Register blueprint in `backend/app.py`
3. Update frontend API client in `frontend/src/services/api.js`

### Styling

The project uses:
- **Tailwind CSS** for utility-first styling
- **shadcn/ui** for pre-built components
- **Lucide React** for icons
- **Recharts** for data visualization

## 🐛 Troubleshooting

### Backend Issues

- **Port already in use**: Change port in `app.py` and update frontend config
- **CORS errors**: Ensure `Flask-CORS` is installed and configured
- **Import errors**: Check Python dependencies in `requirements.txt`

### Frontend Issues

- **API connection failed**: Verify backend is running and ports match
- **Build errors**: Check Node.js version and dependencies
- **Styling issues**: Ensure Tailwind CSS is properly configured

### Common Solutions

1. **Clear browser cache** for styling issues
2. **Restart both servers** after configuration changes
3. **Check console logs** for detailed error messages

## 📝 License

This project is part of the Structural Break Analyzer package and follows the same MIT license.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📞 Support

For issues related to:
- **Web UI**: Create an issue in this repository
- **Core package**: Refer to the main Structural Break Analyzer documentation
- **Deployment**: Check the troubleshooting section above

