from flask import Flask, request, jsonify
from flask_cors import CORS
import os
from api.analysis import analysis_bp
from api.data import data_bp

def create_app():
    app = Flask(__name__)
    
    # Enable CORS for all routes
    CORS(app, origins="*")
    
    # Register blueprints
    app.register_blueprint(analysis_bp, url_prefix='/api/analysis')
    app.register_blueprint(data_bp, url_prefix='/api/data')
    
    @app.route('/api/health', methods=['GET'])
    def health_check():
        return jsonify({
            "status": "healthy", 
            "version": "1.0.0",
            "mode": "production"
        })
    
    @app.route('/', methods=['GET'])
    def root():
        return jsonify({
            "message": "Structural Break Analyzer API",
            "version": "1.0.0",
            "mode": "production",
            "endpoints": {
                "health": "/api/health",
                "data_upload": "/api/data/upload",
                "data_validate": "/api/data/validate",
                "analysis_methods": "/api/analysis/methods",
                "analysis_analyze": "/api/analysis/analyze",
                "data_sample": "/api/data/sample"
            }
        })
    
    return app

app = create_app()

if __name__ == '__main__':
    app = create_app()
    app.run(debug=True, host='0.0.0.0', port=5002)

