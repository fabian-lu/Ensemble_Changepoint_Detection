import os
import pytest
from unittest.mock import Mock, patch, MagicMock
import time
from dotenv import load_dotenv

from structural_break_analyzer.llm.providers import (
    LLMProvider,
    LLMResponse,
    RateLimiter,
    RequestTracker,
    AzureOpenAIProvider,
    OpenAIProvider,
    AnthropicProvider,
    GeminiProvider,
    OllamaProvider,
    LMStudioProvider,
    MistralLocalProvider
)

load_dotenv()


class TestLLMResponse:
    def test_llm_response_creation(self):
        response = LLMResponse(
            content="Test response",
            model="gpt-4",
            usage={"total_tokens": 100},
            cached=False
        )
        
        assert response.content == "Test response"
        assert response.usage["total_tokens"] == 100
        assert response.model == "gpt-4"
        assert response.cached == False

    def test_llm_response_defaults(self):
        response = LLMResponse(content="Test", model="gpt-4")
        
        assert response.content == "Test"
        assert response.model == "gpt-4"
        assert response.usage is None
        assert response.cached == False
        assert response.error is None


class TestRateLimiter:
    """Test rate limiting functionality."""
    
    def test_rate_limiter_basic(self):
        """Test basic rate limiting."""
        limiter = RateLimiter(tokens_per_minute=60, burst_size=10)
        
        # Should be able to acquire tokens immediately
        wait_time = limiter.acquire(5)
        assert wait_time == 0.0
        
        # Should still have tokens left
        wait_time = limiter.acquire(5)
        assert wait_time == 0.0
        
        # Should need to wait for more tokens
        wait_time = limiter.acquire(5)
        assert wait_time > 0.0
        
    def test_rate_limiter_refill(self):
        """Test token refill over time."""
        limiter = RateLimiter(tokens_per_minute=120, burst_size=10)
        
        # Use all tokens
        limiter.acquire(10)
        
        # Wait a bit and check refill
        time.sleep(0.5)
        wait_time = limiter.acquire(1)
        assert wait_time == 0.0  # Should have refilled some tokens


class TestRequestTracker:
    """Test request tracking functionality."""
    
    def test_request_tracker_error_rate(self):
        """Test error rate calculation."""
        tracker = RequestTracker(window_minutes=5)
        
        # Add some successful requests
        for _ in range(7):
            tracker.add_request(success=True)
            
        # Add some failed requests
        for _ in range(3):
            tracker.add_request(success=False)
            
        error_rate = tracker.get_error_rate()
        assert abs(error_rate - 0.3) < 0.01  # Should be 30% error rate
        
    def test_request_tracker_window(self):
        """Test that old requests are removed from window."""
        tracker = RequestTracker(window_minutes=0.001)  # Very short window for testing
        
        tracker.add_request(success=True)
        time.sleep(0.1)  # Wait for window to expire
        tracker.add_request(success=False)
        
        # Old request should be removed
        error_rate = tracker.get_error_rate()
        assert error_rate == 1.0  # Only the failed request should remain


class TestOpenAIProvider:
    """Test OpenAI provider."""
    
    @patch('structural_break_analyzer.llm.providers.openai_provider.OpenAI')
    def test_openai_provider_init(self, mock_openai):
        """Test OpenAI provider initialization."""
        provider = OpenAIProvider(
            api_key="test-key",
            model="gpt-4",
            organization="test-org"
        )
        
        assert provider.model == "gpt-4"
        mock_openai.assert_called_once_with(
            api_key="test-key",
            organization="test-org",
            base_url=None
        )
        
    @patch('structural_break_analyzer.llm.providers.openai_provider.OpenAI')
    def test_openai_provider_call(self, mock_openai):
        """Test OpenAI API call."""
        mock_client = Mock()
        mock_openai.return_value = mock_client
        
        mock_response = Mock()
        mock_response.choices = [Mock(message=Mock(content="Test response"))]
        mock_response.usage = Mock(
            prompt_tokens=10,
            completion_tokens=20,
            total_tokens=30
        )
        mock_client.chat.completions.create.return_value = mock_response
        
        provider = OpenAIProvider(api_key="test-key")
        response = provider._call_api(
            messages=[{"role": "user", "content": "Hello"}],
            temperature=0.5,
            max_tokens=100
        )
        
        assert response.content == "Test response"
        assert response.usage["total_tokens"] == 30
        assert response.error is None
        
    @patch('structural_break_analyzer.llm.providers.openai_provider.OpenAI')
    def test_openai_provider_error_handling(self, mock_openai):
        """Test OpenAI error handling."""
        mock_client = Mock()
        mock_openai.return_value = mock_client
        mock_client.chat.completions.create.side_effect = Exception("API Error")
        
        provider = OpenAIProvider(api_key="test-key")
        response = provider._call_api(
            messages=[{"role": "user", "content": "Hello"}]
        )
        
        assert response.content == ""
        assert "API Error" in response.error


class TestAnthropicProvider:
    """Test Anthropic provider."""
    
    @patch('structural_break_analyzer.llm.providers.anthropic_provider.Anthropic')
    def test_anthropic_provider_init(self, mock_anthropic):
        """Test Anthropic provider initialization."""
        provider = AnthropicProvider(
            api_key="test-key",
            model="claude-3-opus-20240229"
        )
        
        assert provider.model == "claude-3-opus-20240229"
        mock_anthropic.assert_called_once_with(
            api_key="test-key",
            base_url=None
        )
        
    @patch('structural_break_analyzer.llm.providers.anthropic_provider.Anthropic')
    def test_anthropic_provider_call(self, mock_anthropic):
        """Test Anthropic API call."""
        mock_client = Mock()
        mock_anthropic.return_value = mock_client
        
        mock_response = Mock()
        mock_response.content = [Mock(text="Test response")]
        mock_response.usage = Mock(
            input_tokens=10,
            output_tokens=20
        )
        mock_client.messages.create.return_value = mock_response
        
        provider = AnthropicProvider(api_key="test-key")
        response = provider._call_api(
            messages=[
                {"role": "system", "content": "You are helpful"},
                {"role": "user", "content": "Hello"}
            ],
            temperature=0.5,
            max_tokens=100
        )
        
        assert response.content == "Test response"
        assert response.usage["total_tokens"] == 30
        assert response.error is None


class TestGeminiProvider:
    """Test Gemini provider."""
    
    @patch('structural_break_analyzer.llm.providers.gemini_provider.genai')
    def test_gemini_provider_init(self, mock_genai):
        """Test Gemini provider initialization."""
        mock_genai.GenerativeModel.return_value = Mock()
        
        provider = GeminiProvider(
            api_key="test-key",
            model="gemini-pro"
        )
        
        assert provider.model_name == "gemini-pro"
        mock_genai.configure.assert_called_once_with(api_key="test-key")
        mock_genai.GenerativeModel.assert_called_once_with("gemini-pro")
        
    @patch('structural_break_analyzer.llm.providers.gemini_provider.genai')
    def test_gemini_provider_call(self, mock_genai):
        """Test Gemini API call."""
        mock_model = Mock()
        mock_genai.GenerativeModel.return_value = mock_model
        
        mock_response = Mock()
        mock_response.text = "Test response"
        mock_model.generate_content.return_value = mock_response
        
        provider = GeminiProvider(api_key="test-key")
        response = provider._call_api(
            messages=[{"role": "user", "content": "Hello"}],
            temperature=0.5,
            max_tokens=100
        )
        
        assert response.content == "Test response"
        assert response.error is None


class TestOllamaProvider:
    """Test Ollama provider."""
    
    def test_ollama_provider_init(self):
        """Test Ollama provider initialization."""
        provider = OllamaProvider(
            model="llama2",
            base_url="http://localhost:11434"
        )
        
        assert provider.model == "llama2"
        assert provider.base_url == "http://localhost:11434"
        assert provider.chat_endpoint == "http://localhost:11434/api/chat"
        
    @patch('structural_break_analyzer.llm.providers.local_provider.requests.post')
    def test_ollama_provider_call(self, mock_post):
        """Test Ollama API call."""
        mock_response = Mock()
        mock_response.json.return_value = {
            "message": {"content": "Test response"},
            "eval_count": 20,
            "prompt_eval_count": 10
        }
        mock_post.return_value = mock_response
        
        provider = OllamaProvider()
        response = provider._call_api(
            messages=[{"role": "user", "content": "Hello"}],
            temperature=0.5,
            max_tokens=100
        )
        
        assert response.content == "Test response"
        assert response.usage["total_tokens"] == 30
        assert response.error is None
        
        # Check the API was called correctly
        mock_post.assert_called_once()
        call_args = mock_post.call_args
        assert call_args[1]["json"]["model"] == "llama2"
        assert call_args[1]["json"]["messages"] == [{"role": "user", "content": "Hello"}]


class TestLMStudioProvider:
    """Test LM Studio provider."""
    
    def test_lm_studio_provider_init(self):
        """Test LM Studio provider initialization."""
        provider = LMStudioProvider(
            model="local-model",
            base_url="http://localhost:1234/v1"
        )
        
        assert provider.model == "local-model"
        assert provider.api_endpoint == "http://localhost:1234/v1/chat/completions"
        
    @patch('structural_break_analyzer.llm.providers.local_provider.requests.post')
    def test_lm_studio_provider_call(self, mock_post):
        """Test LM Studio API call."""
        mock_response = Mock()
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "Test response"}}],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 20,
                "total_tokens": 30
            }
        }
        mock_post.return_value = mock_response
        
        provider = LMStudioProvider()
        response = provider._call_api(
            messages=[{"role": "user", "content": "Hello"}],
            temperature=0.5,
            max_tokens=100
        )
        
        assert response.content == "Test response"
        assert response.usage["total_tokens"] == 30
        assert response.error is None


class TestAzureOpenAIProvider:
    @pytest.fixture
    def provider_config(self):
        return {
            'azure_endpoint': os.getenv('AZURE_OPENAI_ENDPOINT', 'https://test.openai.azure.com/'),
            'api_key': os.getenv('AZURE_OPENAI_API_KEY', 'test-key'),
            'api_version': os.getenv('AZURE_OPENAI_API_VERSION', '2024-10-21'),
            'deployment_name': os.getenv('AZURE_OPENAI_DEPLOYMENT_NAME', 'gpt-4o')
        }

    @pytest.fixture
    def provider(self, provider_config):
        return AzureOpenAIProvider(**provider_config)

    def test_provider_initialization(self, provider_config):
        provider = AzureOpenAIProvider(**provider_config)
        
        assert provider.deployment_name == provider_config['deployment_name']
        assert provider.client is not None

    @patch('structural_break_analyzer.llm.providers.azure.AzureOpenAI')
    def test_azure_provider_call(self, mock_azure):
        """Test Azure OpenAI API call."""
        mock_client = Mock()
        mock_azure.return_value = mock_client
        
        mock_response = Mock()
        mock_response.choices = [Mock(message=Mock(content="Test response"))]
        mock_response.usage = Mock(
            prompt_tokens=10,
            completion_tokens=20,
            total_tokens=30
        )
        mock_client.chat.completions.create.return_value = mock_response
        
        provider = AzureOpenAIProvider(
            azure_endpoint="https://test.openai.azure.com",
            api_key="test-key",
            deployment_name="gpt-4"
        )
        
        response = provider._call_api(
            messages=[{"role": "user", "content": "Hello"}],
            temperature=0.5,
            max_tokens=100
        )
        
        assert response.content == "Test response"
        assert response.usage["total_tokens"] == 30
        assert response.error is None

    @pytest.mark.integration
    @pytest.mark.skipif(
        not all([
            os.getenv('AZURE_OPENAI_ENDPOINT'),
            os.getenv('AZURE_OPENAI_API_KEY'),
            os.getenv('AZURE_OPENAI_DEPLOYMENT_NAME'),
            os.getenv('AZURE_OPENAI_RUN_TESTS') == '1'
        ]),
        reason="Azure OpenAI integration disabled (set AZURE_OPENAI_RUN_TESTS=1 to enable)"
    )
    def test_real_api_call(self, provider):
        response = provider.generate(
            "Explain what a structural break is in one sentence."
        )
        
        assert isinstance(response, LLMResponse)
        assert response.content
        assert len(response.content) > 10
        assert response.usage is not None
        assert response.usage["total_tokens"] > 0
        assert response.error is None

    def test_caching_functionality(self, provider):
        # Mock the _call_api method to test caching
        with patch.object(provider, '_call_api') as mock_call:
            mock_call.return_value = LLMResponse(
                content="Cached response",
                model="gpt-4o",
                usage={"total_tokens": 50}
            )
            
            # First call
            response1 = provider.generate("Test prompt")
            assert response1.cached == False
            
            # Second call with same prompt should be cached
            response2 = provider.generate("Test prompt")
            assert response2.cached == True
            assert response2.content == "Cached response"
            
            # _call_api should only be called once
            assert mock_call.call_count == 1


class TestProviderCaching:
    """Test caching functionality across providers."""
    
    @patch('structural_break_analyzer.llm.providers.openai_provider.OpenAI')
    def test_cache_hit(self, mock_openai):
        """Test that cached responses are returned."""
        mock_client = Mock()
        mock_openai.return_value = mock_client
        
        mock_response = Mock()
        mock_response.choices = [Mock(message=Mock(content="Test response"))]
        mock_response.usage = None
        mock_client.chat.completions.create.return_value = mock_response
        
        provider = OpenAIProvider(api_key="test-key", cache_enabled=True)
        
        # First call
        response1 = provider.generate("Hello", temperature=0.5)
        assert response1.cached is False
        
        # Second call (should be cached)
        response2 = provider.generate("Hello", temperature=0.5)
        assert response2.cached is True
        assert response2.content == response1.content
        
        # API should only be called once
        mock_client.chat.completions.create.assert_called_once()
        
    @patch('structural_break_analyzer.llm.providers.openai_provider.OpenAI')
    def test_cache_disabled(self, mock_openai):
        """Test that caching can be disabled."""
        mock_client = Mock()
        mock_openai.return_value = mock_client
        
        mock_response = Mock()
        mock_response.choices = [Mock(message=Mock(content="Test response"))]
        mock_response.usage = None
        mock_client.chat.completions.create.return_value = mock_response
        
        provider = OpenAIProvider(api_key="test-key", cache_enabled=False)
        
        # Make two identical calls
        provider.generate("Hello", temperature=0.5)
        provider.generate("Hello", temperature=0.5)
        
        # API should be called twice when cache is disabled
        assert mock_client.chat.completions.create.call_count == 2


# Integration tests (will be skipped unless API keys are provided)
@pytest.mark.integration
class TestProviderIntegration:
    """Integration tests for real API calls."""
    
    @pytest.mark.skipif(
        not os.getenv("OPENAI_API_KEY"),
        reason="OPENAI_API_KEY not set"
    )
    def test_openai_real_call(self):
        """Test real OpenAI API call."""
        api_key = os.getenv("OPENAI_API_KEY")
        provider = OpenAIProvider(api_key=api_key, model="gpt-3.5-turbo")
        response = provider.generate(
            "What is 2+2? Answer with just the number.",
            temperature=0.0,
            max_tokens=10
        )
        
        assert response.error is None
        assert "4" in response.content
        
    @pytest.mark.skipif(
        not os.getenv("ANTHROPIC_API_KEY"),
        reason="ANTHROPIC_API_KEY not set"
    )
    def test_anthropic_real_call(self):
        """Test real Anthropic API call."""
        api_key = os.getenv("ANTHROPIC_API_KEY")
        provider = AnthropicProvider(api_key=api_key, model="claude-3-haiku-20240307")
        response = provider.generate(
            "What is 2+2? Answer with just the number.",
            temperature=0.0,
            max_tokens=10
        )
        
        assert response.error is None
        assert "4" in response.content
        
    @pytest.mark.skipif(
        not os.getenv("GOOGLE_API_KEY"),
        reason="GOOGLE_API_KEY not set"
    )
    def test_gemini_real_call(self):
        """Test real Gemini API call."""
        api_key = os.getenv("GOOGLE_API_KEY")
        provider = GeminiProvider(api_key=api_key, model="gemini-1.5-flash")
        response = provider.generate(
            "What is 2+2? Answer with just the number.",
            temperature=0.0,
            max_tokens=10
        )
        
        assert response.error is None
        assert "4" in response.content