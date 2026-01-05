const API_BASE_URL = 'http://localhost:5001/api';

class AnalysisAPI {
  async request(endpoint, options = {}) {
    const url = `${API_BASE_URL}${endpoint}`;
    const config = {
      headers: {
        'Content-Type': 'application/json',
        ...options.headers,
      },
      ...options,
    };

    try {
      const response = await fetch(url, config);
      const data = await response.json();
      
      if (!response.ok) {
        throw new Error(data.error || `HTTP error! status: ${response.status}`);
      }
      
      return data;
    } catch (error) {
      console.error(`API request failed: ${endpoint}`, error);
      throw error;
    }
  }

  // Health check
  async healthCheck() {
    return this.request('/health');
  }

  // Data endpoints
  async uploadFile(file) {
    const formData = new FormData();
    formData.append('file', file);
    
    return this.request('/data/upload', {
      method: 'POST',
      body: formData,
      headers: {}, // Let browser set Content-Type for FormData
    });
  }

  async validateColumns(csvData, dateCol, valueCol) {
    return this.request('/data/validate', {
      method: 'POST',
      body: JSON.stringify({
        csv_data: csvData,
        date_col: dateCol,
        value_col: valueCol,
      }),
    });
  }

  async getSampleData(points = 200, breaks = 2) {
    return this.request(`/data/sample?points=${points}&breaks=${breaks}`);
  }

  // Analysis endpoints
  async analyzeData(config) {
    return this.request('/analysis/analyze', {
      method: 'POST',
      body: JSON.stringify(config),
    });
  }

  async getAvailableMethods() {
    return this.request('/analysis/methods');
  }

  async preprocessData(csvData, options) {
    return this.request('/analysis/preprocess', {
      method: 'POST',
      body: JSON.stringify({
        csv_data: csvData,
        options,
      }),
    });
  }

  async uploadDocuments(files) {
    const formData = new FormData();
    files.forEach(file => {
      formData.append('documents', file);
    });

    const url = `${API_BASE_URL}/analysis/upload-documents`;
    try {
      const response = await fetch(url, {
        method: 'POST',
        body: formData,
        // Don't set Content-Type header - let browser set it with boundary
      });

      const data = await response.json();
      
      if (!response.ok) {
        throw new Error(data.error || `HTTP error! status: ${response.status}`);
      }
      
      return data;
    } catch (error) {
      console.error('Upload error:', error);
      throw error;
    }
  }
}

export default new AnalysisAPI();

