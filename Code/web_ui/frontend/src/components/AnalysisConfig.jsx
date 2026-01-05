import { useState, useEffect } from 'react';
import { Settings, Brain, Zap, Info, FileText, Upload, Trash2, Loader } from 'lucide-react';
import { Button } from '@/components/ui/button.jsx';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card.jsx';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select.jsx';
import { Switch } from '@/components/ui/switch.jsx';
import { Slider } from '@/components/ui/slider.jsx';
import { Badge } from '@/components/ui/badge.jsx';
import { Textarea } from '@/components/ui/textarea.jsx';
import { Input } from '@/components/ui/input.jsx';
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '@/components/ui/collapsible.jsx';
import api from '../services/api.js';

const AnalysisConfig = ({ uploadResult, columnConfig, llmCredentials, onAnalysisStart }) => {
  const [methods, setMethods] = useState({});
  const [selectedMethod, setSelectedMethod] = useState('ensemble');
  const [parameters, setParameters] = useState({});
  const [enableLLM, setEnableLLM] = useState(false);
  const [dataDescription, setDataDescription] = useState('');
  const [enableRAG, setEnableRAG] = useState(false);
  const [ragDocuments, setRagDocuments] = useState([]);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [analyzing, setAnalyzing] = useState(false);

  useEffect(() => {
    loadMethods();
  }, []);

  // Fallback credentials from localStorage if not supplied by parent
  const effectiveLLMCredentials = (() => {
    if (llmCredentials) return llmCredentials;
    try {
      const saved = localStorage.getItem('llm_credentials');
      return saved ? JSON.parse(saved) : null;
    } catch (e) {
      return null;
    }
  })();

  const loadMethods = async () => {
    try {
      const result = await api.getAvailableMethods();
      setMethods(result.methods);
      
      // Set default parameters for auto method
      if (result.methods.auto) {
        setParameters({});
      }
    } catch (err) {
      console.error('Failed to load methods:', err);
    }
  };

  const handleMethodChange = (method) => {
    setSelectedMethod(method);
    
    // Reset parameters to defaults for the selected method
    const methodInfo = methods[method];
    if (methodInfo?.parameters) {
      const defaultParams = {};
      Object.entries(methodInfo.parameters).forEach(([key, param]) => {
        defaultParams[key] = param.default;
      });
      setParameters(defaultParams);
    } else {
      setParameters({});
    }
  };

  const handleParameterChange = (paramName, value) => {
    setParameters(prev => ({
      ...prev,
      [paramName]: value
    }));
  };

  const handleDocumentUpload = async (event) => {
    const files = Array.from(event.target.files);
    if (files.length === 0) return;

    try {
      // Upload files to backend
      const result = await api.uploadDocuments(files);
      
      // Add uploaded documents to state with their server paths
      const newDocs = result.uploaded_files.map(serverFile => ({
        id: Date.now() + Math.random(),
        name: serverFile.name,
        size: serverFile.size,
        path: serverFile.path,
        uploaded: true
      }));
      
      setRagDocuments(prev => [...prev, ...newDocs]);
      
    } catch (error) {
      console.error('Document upload failed:', error);
      // Add files to UI state but mark as failed
      const failedDocs = files.map(file => ({
        id: Date.now() + Math.random(),
        name: file.name,
        size: file.size,
        uploaded: false,
        error: error.message
      }));
      
      setRagDocuments(prev => [...prev, ...failedDocs]);
    }
  };

  const removeDocument = (docId) => {
    setRagDocuments(prev => prev.filter(doc => doc.id !== docId));
  };

  const startAnalysis = async () => {
    if (!uploadResult || !columnConfig) return;

    setAnalyzing(true);
    
    const analysisConfig = {
      csv_data: uploadResult.csv_data,
      method: selectedMethod,
      value_col: columnConfig.valueColumn,
      date_col: columnConfig.dateColumn,
      parameters,
      explain: enableLLM && !!effectiveLLMCredentials,
      data_description: dataDescription || 'uploaded time series data',
      enable_rag: enableRAG && ragDocuments.length > 0,
      rag_documents: ragDocuments,
      llm_config: enableLLM && effectiveLLMCredentials ? {
        provider: effectiveLLMCredentials.provider,
        api_key: effectiveLLMCredentials.api_key,
        ...effectiveLLMCredentials.additional
      } : null
    };

    try {
      const result = await api.analyzeData(analysisConfig);
      onAnalysisStart(result);
    } catch (err) {
      console.error('Analysis failed:', err);
      // Handle error - could show toast or error state
    } finally {
      setAnalyzing(false);
    }
  };

  const renderParameterInput = (paramName, paramConfig) => {
    const value = parameters[paramName] ?? paramConfig.default;

    switch (paramConfig.type) {
      case 'int':
        return (
          <div className="space-y-2">
            <div className="flex justify-between">
              <span className="text-sm">{value}</span>
              <span className="text-xs text-muted-foreground">
                {paramConfig.min} - {paramConfig.max}
              </span>
            </div>
            <Slider
              value={[value]}
              onValueChange={([newValue]) => handleParameterChange(paramName, newValue)}
              min={paramConfig.min}
              max={paramConfig.max}
              step={1}
              className="w-full"
            />
          </div>
        );
      
      case 'float':
        return (
          <div className="space-y-2">
            <div className="flex justify-between">
              <span className="text-sm">{value.toFixed(1)}</span>
              <span className="text-xs text-muted-foreground">
                {paramConfig.min} - {paramConfig.max}
              </span>
            </div>
            <Slider
              value={[value]}
              onValueChange={([newValue]) => handleParameterChange(paramName, newValue)}
              min={paramConfig.min}
              max={paramConfig.max}
              step={0.1}
              className="w-full"
            />
          </div>
        );
      
      case 'select':
        return (
          <Select value={value} onValueChange={(newValue) => handleParameterChange(paramName, newValue)}>
            <SelectTrigger>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {paramConfig.options.map((option) => (
                <SelectItem key={option} value={option}>
                  {option}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        );
      case 'boolean':
        return (
          <div className="flex items-center gap-2">
            <Switch
              checked={!!value}
              onCheckedChange={(checked) => handleParameterChange(paramName, checked)}
            />
            <span className="text-sm">{value ? 'Enabled' : 'Disabled'}</span>
          </div>
        );
      
      default:
        return null;
    }
  };

  const canAnalyze = uploadResult && columnConfig && selectedMethod;
  const currentMethod = methods[selectedMethod];

  return (
    <Card className="w-full">
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <Settings className="h-5 w-5" />
          Analysis Configuration
        </CardTitle>
        <CardDescription>
          Configure the structural break detection method and parameters
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-6">
        {/* Method Selection */}
        <div className="space-y-3">
          <label className="text-sm font-medium">Detection Method</label>
          <Select value={selectedMethod} onValueChange={handleMethodChange}>
            <SelectTrigger>
              <SelectValue placeholder="Select detection method" />
            </SelectTrigger>
            <SelectContent>
              {/* Priority: Ensemble, Auto */}
              {['ensemble','auto'].filter(k => methods[k]).map((key) => (
                <SelectItem key={key} value={key}>
                  {methods[key].name}
                </SelectItem>
              ))}
              {/* Divider for individual methods */}
              {Object.keys(methods).length > 2 && (
                <div className="px-2 py-1 text-xs text-muted-foreground select-none pointer-events-none">
                  — Individual methods (choose carefully) —
                </div>
              )}
              {/* Rest of methods */}
              {Object.entries(methods)
                .filter(([key]) => !['ensemble','auto'].includes(key))
                .map(([key, method]) => (
                  <SelectItem key={key} value={key}>
                    {method.name}
                  </SelectItem>
                ))}
            </SelectContent>
          </Select>
          
          {currentMethod && (
            <div className="p-3 bg-muted rounded-lg space-y-2">
              <p className="text-sm">{currentMethod.description}</p>
              {currentMethod.recommended_for && (
                <Badge variant="secondary" className="text-xs">
                  Best for: {currentMethod.recommended_for}
                </Badge>
              )}
            </div>
          )}
        </div>

        {/* Method Parameters */}
        {currentMethod?.parameters && Object.keys(currentMethod.parameters).length > 0 && (
          <Collapsible open={showAdvanced} onOpenChange={setShowAdvanced}>
            <CollapsibleTrigger asChild>
              <Button variant="outline" className="w-full justify-between">
                <span>Method Parameters</span>
                <Settings className="h-4 w-4" />
              </Button>
            </CollapsibleTrigger>
            <CollapsibleContent className="space-y-4 mt-4">
              {Object.entries(currentMethod.parameters).map(([paramName, paramConfig]) => (
                <div key={paramName} className="space-y-2">
                  <div className="flex items-center gap-2">
                    <label className="text-sm font-medium capitalize">
                      {paramName.replace(/_/g, ' ')}
                    </label>
                    {paramConfig.description && (
                      <div className="group relative">
                        <Info className="h-3 w-3 text-muted-foreground cursor-help" />
                        <div className="absolute bottom-full left-1/2 transform -translate-x-1/2 mb-2 px-2 py-1 bg-popover text-popover-foreground text-xs rounded shadow-lg opacity-0 group-hover:opacity-100 transition-opacity pointer-events-none whitespace-nowrap z-10">
                          {paramConfig.description}
                        </div>
                      </div>
                    )}
                  </div>
                  {renderParameterInput(paramName, paramConfig)}
                </div>
              ))}
            </CollapsibleContent>
          </Collapsible>
        )}

        {/* LLM Explanations */}
        <div className="space-y-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Brain className="h-4 w-4" />
              <label className="text-sm font-medium">AI Explanations</label>
            </div>
            <Switch
              checked={enableLLM}
              onCheckedChange={setEnableLLM}
            />
          </div>
          {enableLLM && !effectiveLLMCredentials && (
            <p className="text-xs text-orange-600">
              ⚠️ LLM credentials not configured. Click the settings button to add API credentials.
            </p>
          )}
          {enableLLM && effectiveLLMCredentials && (
            <p className="text-xs text-green-600">
              ✓ Using {effectiveLLMCredentials.provider} for AI explanations
            </p>
          )}
          
          {/* Data Description for AI Context */}
          {enableLLM && effectiveLLMCredentials && (
            <div className="space-y-2">
              <label className="text-sm font-medium">Data Description (Optional)</label>
              <Textarea
                placeholder="Describe your time series data to help AI provide better explanations (e.g., 'Monthly sales data for retail store', 'Daily stock prices for AAPL')"
                value={dataDescription}
                onChange={(e) => setDataDescription(e.target.value)}
                rows={2}
                className="text-sm"
              />
              <p className="text-xs text-muted-foreground">
                Provide context about your data to get more relevant AI explanations
              </p>
            </div>
          )}
          
          {/* RAG Document Context */}
          {enableLLM && effectiveLLMCredentials && (
            <Collapsible>
              <CollapsibleTrigger asChild>
                <Button variant="outline" className="w-full justify-between">
                  <span className="flex items-center gap-2">
                    <FileText className="h-4 w-4" />
                    Document Context (RAG) - {ragDocuments.length} files
                  </span>
                  <Settings className="h-4 w-4" />
                </Button>
              </CollapsibleTrigger>
              <CollapsibleContent className="space-y-4 mt-4">
                <div className="space-y-2">
                  <div className="flex items-center gap-2 mb-2">
                    <Switch
                      checked={enableRAG}
                      onCheckedChange={setEnableRAG}
                    />
                    <label className="text-sm font-medium">Enable RAG Context</label>
                  </div>
                  <p className="text-xs text-muted-foreground mb-4">
                    Upload documents (PDFs, articles, reports) to provide AI with additional context for explaining structural breaks
                  </p>
                </div>

                {enableRAG && (
                  <div className="space-y-4">
                    {/* File Upload */}
                    <div className="border-2 border-dashed border-muted-foreground/25 rounded-lg p-4">
                      <Input
                        type="file"
                        multiple
                        accept=".pdf,.txt,.md,.doc,.docx"
                        onChange={handleDocumentUpload}
                        className="w-full"
                      />
                      <p className="text-xs text-muted-foreground mt-2">
                        Supported formats: PDF, TXT, MD, DOC, DOCX
                      </p>
                    </div>

                    {/* Document List */}
                    {ragDocuments.length > 0 && (
                      <div className="space-y-2">
                        <p className="text-sm font-medium">Uploaded Documents:</p>
                        {ragDocuments.map((doc) => (
                          <div key={doc.id} className="flex items-center justify-between p-2 bg-muted rounded">
                            <div className="flex items-center gap-2">
                              <FileText className="h-4 w-4" />
                              <span className="text-sm">{doc.name}</span>
                              <span className="text-xs text-muted-foreground">
                                ({Math.round(doc.size / 1024)}KB)
                              </span>
                              {doc.uploaded && (
                                <Badge variant="secondary" className="text-xs">✓ Uploaded</Badge>
                              )}
                              {doc.error && (
                                <Badge variant="destructive" className="text-xs">✗ Failed</Badge>
                              )}
                            </div>
                            <Button
                              variant="ghost"
                              size="sm"
                              onClick={() => removeDocument(doc.id)}
                            >
                              <Trash2 className="h-3 w-3" />
                            </Button>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </CollapsibleContent>
            </Collapsible>
          )}
        </div>

        {/* Analysis Button */}
        <Button 
          onClick={startAnalysis}
          disabled={!canAnalyze || analyzing}
          className="w-full"
          size="lg"
        >
          {analyzing ? (
            <Loader className="h-4 w-4 mr-2 animate-spin" />
          ) : (
            <Zap className="h-4 w-4 mr-2" />
          )}
          {analyzing ? 'Analyzing...' : 'Start Analysis'}
        </Button>

        {/* Loading Indicator */}
        {analyzing && (
          <div className="p-4 bg-blue-50 dark:bg-blue-950 border border-blue-200 dark:border-blue-800 rounded-lg">
            <div className="flex items-center gap-3">
              <Loader className="h-5 w-5 animate-spin text-blue-600" />
              <div>
                <p className="font-medium text-blue-900 dark:text-blue-100">Running Analysis</p>
                <p className="text-sm text-blue-600 dark:text-blue-300">
                  Detecting structural breaks using {methods[selectedMethod]?.name}...
                </p>
                {enableLLM && llmCredentials && (
                  <p className="text-xs text-blue-500 dark:text-blue-400 mt-1">
                    AI explanations will be generated after detection completes
                  </p>
                )}
              </div>
            </div>
          </div>
        )}

        {/* Analysis Summary */}
        {canAnalyze && (
          <div className="p-3 bg-muted rounded-lg text-sm space-y-1">
            <p><strong>Data:</strong> {uploadResult.shape[0]} rows, {uploadResult.shape[1]} columns</p>
            <p><strong>Method:</strong> {currentMethod?.name}</p>
            <p><strong>Columns:</strong> {columnConfig.dateColumn} → {columnConfig.valueColumn}</p>
            {enableLLM && <p><strong>AI Explanations:</strong> Enabled</p>}
            {enableRAG && ragDocuments.length > 0 && (
              <p><strong>RAG Context:</strong> {ragDocuments.filter(doc => doc.uploaded).length} documents uploaded</p>
            )}
          </div>
        )}
      </CardContent>
    </Card>
  );
};

export default AnalysisConfig;
