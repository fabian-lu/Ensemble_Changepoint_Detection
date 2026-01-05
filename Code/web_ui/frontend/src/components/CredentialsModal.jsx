import { useState, useEffect } from 'react';
import { Settings, Brain, Key, Eye, EyeOff } from 'lucide-react';
import { Button } from '@/components/ui/button.jsx';
import { Input } from '@/components/ui/input.jsx';
import { Label } from '@/components/ui/label.jsx';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select.jsx';
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog.jsx';
import { Alert, AlertDescription } from '@/components/ui/alert.jsx';

const CredentialsModal = ({ isOpen, onCredentialsSet }) => {
  const [provider, setProvider] = useState('openai');
  const [apiKey, setApiKey] = useState('');
  const [showKey, setShowKey] = useState(false);
  const [additionalConfig, setAdditionalConfig] = useState({
    azure_endpoint: '',
    deployment_name: '',
    model: ''
  });

  // Load saved credentials on mount
  useEffect(() => {
    const saved = localStorage.getItem('llm_credentials');
    if (saved) {
      try {
        const parsed = JSON.parse(saved);
        setProvider(parsed.provider || 'openai');
        setApiKey(parsed.api_key || '');
        setAdditionalConfig(parsed.additional || {});
      } catch (e) {
        console.error('Failed to load saved credentials:', e);
      }
    }
  }, []);

  const handleSave = () => {
    if (!apiKey.trim()) {
      return;
    }

    const credentials = {
      provider,
      api_key: apiKey,
      additional: additionalConfig
    };

    // Save to localStorage
    localStorage.setItem('llm_credentials', JSON.stringify(credentials));
    
    // Pass to parent
    onCredentialsSet(credentials);
  };

  const handleSkip = () => {
    onCredentialsSet(null);
  };

  const renderAdditionalFields = () => {
    switch (provider) {
      case 'azure':
        return (
          <>
            <div className="space-y-2">
              <Label htmlFor="azure-endpoint">Azure Endpoint</Label>
              <Input
                id="azure-endpoint"
                type="url"
                placeholder="https://your-resource.openai.azure.com/"
                value={additionalConfig.azure_endpoint || ''}
                onChange={(e) => setAdditionalConfig(prev => ({
                  ...prev,
                  azure_endpoint: e.target.value
                }))}
              />
            </div>
            <div className="space-y-2">
              <Label htmlFor="deployment-name">Deployment Name</Label>
              <Input
                id="deployment-name"
                placeholder="gpt-4-deployment"
                value={additionalConfig.deployment_name || ''}
                onChange={(e) => setAdditionalConfig(prev => ({
                  ...prev,
                  deployment_name: e.target.value
                }))}
              />
            </div>
          </>
        );
      case 'anthropic':
        return (
          <div className="space-y-2">
            <Label htmlFor="model">Model (optional)</Label>
            <Select 
              value={additionalConfig.model || 'claude-3-sonnet-20240229'} 
              onValueChange={(value) => setAdditionalConfig(prev => ({
                ...prev,
                model: value
              }))}
            >
              <SelectTrigger>
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="claude-3-sonnet-20240229">Claude 3 Sonnet</SelectItem>
                <SelectItem value="claude-3-opus-20240229">Claude 3 Opus</SelectItem>
                <SelectItem value="claude-3-haiku-20240307">Claude 3 Haiku</SelectItem>
              </SelectContent>
            </Select>
          </div>
        );
      case 'openai':
        return (
          <div className="space-y-2">
            <Label htmlFor="model">Model (optional)</Label>
            <Select 
              value={additionalConfig.model || 'gpt-4'} 
              onValueChange={(value) => setAdditionalConfig(prev => ({
                ...prev,
                model: value
              }))}
            >
              <SelectTrigger>
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="gpt-4">GPT-4</SelectItem>
                <SelectItem value="gpt-4-turbo">GPT-4 Turbo</SelectItem>
                <SelectItem value="gpt-3.5-turbo">GPT-3.5 Turbo</SelectItem>
              </SelectContent>
            </Select>
          </div>
        );
      default:
        return null;
    }
  };

  return (
    <Dialog open={isOpen} onOpenChange={handleSkip}>
      <DialogContent className="sm:max-w-md">
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2">
            <Brain className="h-5 w-5" />
            AI Explanations Setup
          </DialogTitle>
          <DialogDescription>
            Configure your LLM API credentials to enable AI-powered explanations for structural breaks.
          </DialogDescription>
        </DialogHeader>

        <div className="space-y-4">
          <Alert>
            <Settings className="h-4 w-4" />
            <AlertDescription>
              Your credentials are stored locally and never sent to our servers. They're only used to make direct API calls to your chosen LLM provider.
            </AlertDescription>
          </Alert>

          <div className="space-y-2">
            <Label>LLM Provider</Label>
            <Select value={provider} onValueChange={setProvider}>
              <SelectTrigger>
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="openai">OpenAI</SelectItem>
                <SelectItem value="anthropic">Anthropic (Claude)</SelectItem>
                <SelectItem value="azure">Azure OpenAI</SelectItem>
              </SelectContent>
            </Select>
          </div>

          <div className="space-y-2">
            <Label htmlFor="api-key">API Key</Label>
            <div className="relative">
              <Input
                id="api-key"
                type={showKey ? 'text' : 'password'}
                placeholder={provider === 'openai' ? 'sk-...' : provider === 'anthropic' ? 'sk-ant-...' : 'Your API key'}
                value={apiKey}
                onChange={(e) => setApiKey(e.target.value)}
                className="pr-10"
              />
              <Button
                type="button"
                variant="ghost"
                size="sm"
                className="absolute right-0 top-0 h-full px-3 py-2 hover:bg-transparent"
                onClick={() => setShowKey(!showKey)}
              >
                {showKey ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
              </Button>
            </div>
          </div>

          {renderAdditionalFields()}

          <div className="flex justify-between gap-3 pt-4">
            <Button variant="outline" onClick={handleSkip}>
              Skip for now
            </Button>
            <Button onClick={handleSave} disabled={!apiKey.trim()}>
              <Key className="h-4 w-4 mr-2" />
              Save & Continue
            </Button>
          </div>
        </div>
      </DialogContent>
    </Dialog>
  );
};

export default CredentialsModal;