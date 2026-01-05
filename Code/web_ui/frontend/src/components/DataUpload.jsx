import { useState, useCallback } from 'react';
import { Upload, FileText, AlertCircle, CheckCircle } from 'lucide-react';
import { Button } from '@/components/ui/button.jsx';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card.jsx';
import { Alert, AlertDescription } from '@/components/ui/alert.jsx';
import { Badge } from '@/components/ui/badge.jsx';
import api from '../services/api.js';

const DataUpload = ({ onDataUploaded, onSampleDataLoaded }) => {
  const [dragActive, setDragActive] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadResult, setUploadResult] = useState(null);
  const [error, setError] = useState(null);

  const handleDrag = useCallback((e) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === "dragenter" || e.type === "dragover") {
      setDragActive(true);
    } else if (e.type === "dragleave") {
      setDragActive(false);
    }
  }, []);

  const handleDrop = useCallback((e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFile(e.dataTransfer.files[0]);
    }
  }, []);

  const handleFileInput = (e) => {
    if (e.target.files && e.target.files[0]) {
      handleFile(e.target.files[0]);
    }
  };

  const handleFile = async (file) => {
    if (!file.name.match(/\.(csv|xlsx|xls)$/i)) {
      setError('Please upload a CSV or Excel file');
      return;
    }

    setUploading(true);
    setError(null);
    setUploadResult(null);

    try {
      const result = await api.uploadFile(file);
      setUploadResult(result);
      onDataUploaded(result);
    } catch (err) {
      setError(err.message);
    } finally {
      setUploading(false);
    }
  };

  const loadSampleData = async () => {
    setUploading(true);
    setError(null);
    setUploadResult(null);

    try {
      const result = await api.getSampleData(200, 2);
      if (result.success) {
        // Create a mock upload result structure that matches real upload format
        const mockResult = {
          success: true,
          filename: 'sample_data.csv',
          shape: result.info.shape,
          columns: result.info.columns,
          preview: result.info.preview,
          csv_data: result.csv_data,
          // Add detected candidates for consistency
          date_candidates: result.info.columns.filter(col => 
            col.toLowerCase().includes('date') || col.toLowerCase().includes('time')
          ),
          value_candidates: result.info.columns.filter(col => 
            col.toLowerCase().includes('value') || col.toLowerCase().includes('price')
          )
        };
        setUploadResult(mockResult);
        onSampleDataLoaded(mockResult);
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setUploading(false);
    }
  };

  return (
    <Card className="w-full">
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <FileText className="h-5 w-5" />
          Data Upload
        </CardTitle>
        <CardDescription>
          Upload your time series data or use sample data to get started
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        {/* Upload Area */}
        <div
          className={`border-2 border-dashed rounded-lg p-8 text-center transition-colors relative ${
            dragActive 
              ? 'border-primary bg-primary/5' 
              : 'border-muted-foreground/25 hover:border-muted-foreground/50'
          }`}
          onDragEnter={handleDrag}
          onDragLeave={handleDrag}
          onDragOver={handleDrag}
          onDrop={handleDrop}
        >
          <Upload className="mx-auto h-12 w-12 text-muted-foreground mb-4" />
          <div className="space-y-2">
            <p className="text-lg font-medium">
              Drop your CSV or Excel file here
            </p>
            <p className="text-sm text-muted-foreground">
              or click to browse files
            </p>
          </div>
          <input
            type="file"
            accept=".csv,.xlsx,.xls"
            onChange={handleFileInput}
            className="absolute inset-0 w-full h-full opacity-0 cursor-pointer"
            disabled={uploading}
            aria-label="Upload CSV or Excel file"
          />
        </div>

        {/* Sample Data Button */}
        <div className="flex justify-center">
          <Button 
            variant="outline" 
            onClick={loadSampleData}
            disabled={uploading}
          >
            Use Sample Data
          </Button>
        </div>

        {/* Loading State */}
        {uploading && (
          <Alert>
            <AlertCircle className="h-4 w-4" />
            <AlertDescription>
              Processing file...
            </AlertDescription>
          </Alert>
        )}

        {/* Error State */}
        {error && (
          <Alert variant="destructive">
            <AlertCircle className="h-4 w-4" />
            <AlertDescription>{error}</AlertDescription>
          </Alert>
        )}

        {/* Success State */}
        {uploadResult && (
          <Alert>
            <CheckCircle className="h-4 w-4" />
            <AlertDescription>
              <div className="space-y-2">
                <p>File uploaded successfully: <strong>{uploadResult.filename}</strong></p>
                <div className="flex gap-2 flex-wrap">
                  <Badge variant="secondary">
                    {uploadResult.shape[0]} rows
                  </Badge>
                  <Badge variant="secondary">
                    {uploadResult.shape[1]} columns
                  </Badge>
                </div>
                <p className="text-sm">
                  Columns: {uploadResult.columns.join(', ')}
                </p>
                {uploadResult.date_candidates?.length > 0 && (
                  <div className="mt-2">
                    <p className="text-sm font-medium">Detected date columns: 
                      <span className="font-normal ml-1">
                        {uploadResult.date_candidates.join(', ')}
                      </span>
                    </p>
                  </div>
                )}
                {uploadResult.value_candidates?.length > 0 && (
                  <div>
                    <p className="text-sm font-medium">Detected numeric columns: 
                      <span className="font-normal ml-1">
                        {uploadResult.value_candidates.join(', ')}
                      </span>
                    </p>
                  </div>
                )}
              </div>
            </AlertDescription>
          </Alert>
        )}
      </CardContent>
    </Card>
  );
};

export default DataUpload;
