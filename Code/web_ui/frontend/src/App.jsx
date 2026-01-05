import { useState, useEffect } from 'react';
import { Activity, Github, ExternalLink, Settings } from 'lucide-react';
import { Button } from '@/components/ui/button.jsx';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card.jsx';
import { Badge } from '@/components/ui/badge.jsx';
import DataUpload from './components/DataUpload.jsx';
import ColumnSelector from './components/ColumnSelector.jsx';
import AnalysisConfig from './components/AnalysisConfig.jsx';
import ResultsVisualization from './components/ResultsVisualization.jsx';
import ThemeToggle from './components/ThemeToggle.jsx';
import CredentialsModal from './components/CredentialsModal.jsx';
import './App.css';

function App() {
  const [uploadResult, setUploadResult] = useState(null);
  const [columnConfig, setColumnConfig] = useState(null);
  const [analysisResult, setAnalysisResult] = useState(null);
  const [currentStep, setCurrentStep] = useState(1);
  const [showCredentialsModal, setShowCredentialsModal] = useState(false);
  const [llmCredentials, setLlmCredentials] = useState(null);

  // Check for existing credentials on app load
  useEffect(() => {
    const saved = localStorage.getItem('llm_credentials');
    if (saved) {
      try {
        setLlmCredentials(JSON.parse(saved));
      } catch (e) {
        console.error('Failed to load saved credentials:', e);
      }
    }
    
    // Show modal after a brief delay if no credentials exist
    const timer = setTimeout(() => {
      if (!saved) {
        setShowCredentialsModal(true);
      }
    }, 1000);

    return () => clearTimeout(timer);
  }, []);

  const handleCredentialsSet = (credentials) => {
    setLlmCredentials(credentials);
    setShowCredentialsModal(false);
  };

  const openCredentialsModal = () => {
    setShowCredentialsModal(true);
  };

  const handleDataUploaded = (result) => {
    setUploadResult(result);
    setColumnConfig(null);
    setAnalysisResult(null);
    setCurrentStep(2);
  };

  const handleSampleDataLoaded = (result) => {
    setUploadResult(result);
    setColumnConfig(null);
    setAnalysisResult(null);
    setCurrentStep(2);
  };

  const handleColumnsSelected = (config) => {
    setColumnConfig(config);
    setAnalysisResult(null);
    setCurrentStep(3);
  };

  const handleAnalysisComplete = (result) => {
    setAnalysisResult(result);
    setCurrentStep(4);
  };

  const resetAnalysis = () => {
    setUploadResult(null);
    setColumnConfig(null);
    setAnalysisResult(null);
    setCurrentStep(1);
  };

  const steps = [
    { number: 1, title: 'Upload Data', description: 'Upload your time series data' },
    { number: 2, title: 'Select Columns', description: 'Choose date and value columns' },
    { number: 3, title: 'Configure Analysis', description: 'Set detection method and parameters' },
    { number: 4, title: 'View Results', description: 'Analyze structural breaks' }
  ];

  return (
    <div className="min-h-screen bg-background">
      {/* Header */}
      <header className="sticky top-0 z-50 border-b bg-card shadow-sm">
        <div className="container mx-auto px-4 py-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              <Activity className="h-8 w-8 text-primary" />
              <div>
                <h1 className="text-2xl font-bold">Structural Break Analyzer</h1>
                <p className="text-sm text-muted-foreground">
                  Detect and analyze structural breaks in time series data
                </p>
              </div>
            </div>
            <div className="flex items-center gap-2">
              <Button 
                variant="outline" 
                size="sm" 
                onClick={openCredentialsModal}
                title="LLM Settings"
              >
                <Settings className="h-4 w-4 mr-2" />
                {llmCredentials ? 'LLM Settings' : 'Configure LLM'}
              </Button>
              <ThemeToggle />
              <Button variant="outline" size="sm" asChild>
                <a href="https://github.com" target="_blank" rel="noopener noreferrer">
                  <Github className="h-4 w-4 mr-2" />
                  GitHub
                </a>
              </Button>
            </div>
          </div>
        </div>
      </header>

      {/* Progress Steps */}
      <div className="sticky top-20 z-40 bg-background border-b shadow-sm">
        <div className="container mx-auto px-4 py-6">
          <div className="flex items-center justify-between mb-2">
          {steps.map((step, index) => (
            <div key={step.number} className="flex items-center">
              <div className={`flex items-center gap-3 ${index < steps.length - 1 ? 'flex-1' : ''}`}>
                <div className={`
                  w-10 h-10 rounded-full flex items-center justify-center text-sm font-medium
                  ${currentStep >= step.number 
                    ? 'bg-primary text-primary-foreground' 
                    : 'bg-muted text-muted-foreground'
                  }
                `}>
                  {step.number}
                </div>
                <div className="hidden md:block">
                  <div className={`font-medium ${currentStep >= step.number ? 'text-foreground' : 'text-muted-foreground'}`}>
                    {step.title}
                  </div>
                  <div className="text-xs text-muted-foreground">
                    {step.description}
                  </div>
                </div>
              </div>
              {index < steps.length - 1 && (
                <div className={`hidden md:block flex-1 h-px mx-4 ${currentStep > step.number ? 'bg-primary' : 'bg-border'}`} />
              )}
            </div>
          ))}
          </div>
        </div>
      </div>

      {/* Main Content */}
      <div className="container mx-auto px-4 py-6">
        <div className="space-y-6">
          {/* Step 1: Data Upload */}
          {currentStep >= 1 && (
            <DataUpload 
              onDataUploaded={handleDataUploaded}
              onSampleDataLoaded={handleSampleDataLoaded}
            />
          )}

          {/* Step 2: Column Selection */}
          {currentStep >= 2 && uploadResult && (
            <ColumnSelector 
              uploadResult={uploadResult}
              onColumnsSelected={handleColumnsSelected}
            />
          )}

          {/* Step 3: Analysis Configuration */}
          {currentStep >= 3 && uploadResult && columnConfig && (
            <AnalysisConfig 
              uploadResult={uploadResult}
              columnConfig={columnConfig}
              llmCredentials={llmCredentials}
              onAnalysisStart={handleAnalysisComplete}
            />
          )}

          {/* Step 4: Results */}
          {currentStep >= 4 && analysisResult && (
            <ResultsVisualization 
              analysisResult={analysisResult}
              uploadResult={uploadResult}
              columnConfig={columnConfig}
            />
          )}

          {/* Reset Button */}
          {currentStep > 1 && (
            <div className="flex justify-center pt-6">
              <Button variant="outline" onClick={resetAnalysis}>
                Start New Analysis
              </Button>
            </div>
          )}
        </div>
      </div>

      {/* Footer */}
      <footer className="border-t bg-card mt-12">
        <div className="container mx-auto px-4 py-6">
          <div className="flex items-center justify-between text-sm text-muted-foreground">
            <div>
              Built with React, Flask, and modern web technologies
            </div>
            <div>
              Structural Break Analyzer v2.0
            </div>
          </div>
        </div>
      </footer>

      {/* Credentials Modal */}
      <CredentialsModal
        isOpen={showCredentialsModal}
        onCredentialsSet={handleCredentialsSet}
      />
    </div>
  );
}

export default App;
