"""
Tests for AWS Bedrock LLM client.
"""

import json
import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from botocore.exceptions import ClientError

from graphiti_core.llm_client.bedrock_client import BedrockClient
from graphiti_core.llm_client.config import LLMConfig, ModelSize
from graphiti_core.llm_client.errors import RateLimitError
from graphiti_core.prompts.models import Message


@pytest.fixture
def bedrock_client():
    """Create a BedrockClient instance for testing."""
    config = LLMConfig(
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        small_model="anthropic.claude-3-haiku-20240307-v1:0",
        temperature=0.0,
        max_tokens=1000,
    )
    with patch('boto3.Session') as mock_session:
        mock_client = MagicMock()
        mock_client.meta.region_name = 'us-east-1'
        mock_session.return_value.client.return_value = mock_client
        
        with patch.dict('os.environ', {'AWS_PROFILE': 'test-profile'}):
            client = BedrockClient(config=config, region_name='us-east-1')
            return client


@pytest.fixture
def sample_messages():
    """Create sample messages for testing."""
    return [
        Message(role="system", content="You are a helpful assistant."),
        Message(role="user", content="What is the capital of France?"),
    ]


@pytest.mark.asyncio
async def test_bedrock_client_initialization():
    """Test BedrockClient initialization with various configurations."""
    # Test without AWS_PROFILE - should raise error
    with patch.dict('os.environ', {}, clear=True):
        with pytest.raises(ValueError) as exc_info:
            BedrockClient()
        assert "AWS_PROFILE environment variable must be set" in str(exc_info.value)
    
    # Test with AWS_PROFILE in environment
    with patch('boto3.Session') as mock_session:
        mock_client = MagicMock()
        mock_client.meta.region_name = 'us-west-2'
        mock_session.return_value.client.return_value = mock_client
        
        with patch.dict('os.environ', {'AWS_PROFILE': 'test-profile'}):
            client = BedrockClient()
            assert client.client is not None
            assert client.region_name == 'us-west-2'
            assert client.aws_profile == 'test-profile'
            mock_session.assert_called_with(profile_name='test-profile')
    
    # Test with explicit aws_profile parameter
    with patch('boto3.Session') as mock_session:
        mock_client = MagicMock()
        mock_client.meta.region_name = 'eu-west-1'
        mock_session.return_value.client.return_value = mock_client
        
        # Clear environment to ensure parameter is used
        with patch.dict('os.environ', {}, clear=True):
            client = BedrockClient(
                region_name='eu-west-1',
                aws_profile='explicit-profile',
            )
            
            assert client.aws_profile == 'explicit-profile'
            mock_session.assert_called_with(profile_name='explicit-profile')


def test_convert_messages_to_bedrock_format(bedrock_client, sample_messages):
    """Test message conversion to Bedrock format."""
    bedrock_messages = bedrock_client._convert_messages_to_bedrock_format(sample_messages)
    
    assert len(bedrock_messages) == 2
    assert bedrock_messages[0]['role'] == 'assistant'  # system -> assistant
    assert bedrock_messages[0]['content'][0]['text'] == "You are a helpful assistant."
    assert bedrock_messages[1]['role'] == 'user'
    assert bedrock_messages[1]['content'][0]['text'] == "What is the capital of France?"


def test_extract_json_from_response(bedrock_client):
    """Test JSON extraction from various response formats."""
    # Test direct JSON
    response = '{"answer": "Paris", "confidence": 0.95}'
    result = bedrock_client._extract_json_from_response(response)
    assert result == {"answer": "Paris", "confidence": 0.95}
    
    # Test JSON embedded in text
    response = 'The answer is: {"answer": "Paris", "confidence": 0.95}'
    result = bedrock_client._extract_json_from_response(response)
    assert result == {"answer": "Paris", "confidence": 0.95}
    
    # Test non-JSON response
    response = 'The capital of France is Paris.'
    result = bedrock_client._extract_json_from_response(response)
    assert result == {"result": "The capital of France is Paris."}


@pytest.mark.asyncio
async def test_generate_response_success(bedrock_client, sample_messages):
    """Test successful response generation."""
    mock_response = {
        'output': {
            'message': {
                'content': [{
                    'text': '{"answer": "The capital of France is Paris."}'
                }]
            }
        }
    }
    
    bedrock_client.client.converse = MagicMock(return_value=mock_response)
    
    result = await bedrock_client._generate_response(
        messages=sample_messages,
        max_tokens=100,
        model_size=ModelSize.medium,
    )
    
    assert result == {"answer": "The capital of France is Paris."}
    
    # Verify API call
    bedrock_client.client.converse.assert_called_once()
    call_args = bedrock_client.client.converse.call_args
    assert call_args.kwargs['modelId'] == "anthropic.claude-3-sonnet-20240229-v1:0"
    assert call_args.kwargs['inferenceConfig']['maxTokens'] == 100
    assert call_args.kwargs['inferenceConfig']['temperature'] == 0.0


@pytest.mark.asyncio
async def test_generate_response_with_small_model(bedrock_client, sample_messages):
    """Test response generation with small model."""
    mock_response = {
        'output': {
            'message': {
                'content': [{
                    'text': '{"answer": "Paris"}'
                }]
            }
        }
    }
    
    bedrock_client.client.converse = MagicMock(return_value=mock_response)
    
    result = await bedrock_client._generate_response(
        messages=sample_messages,
        model_size=ModelSize.small,
    )
    
    assert result == {"answer": "Paris"}
    
    # Verify small model was used
    call_args = bedrock_client.client.converse.call_args
    assert call_args.kwargs['modelId'] == "anthropic.claude-3-haiku-20240307-v1:0"


@pytest.mark.asyncio
async def test_generate_response_rate_limit_error(bedrock_client, sample_messages):
    """Test rate limit error handling."""
    error = ClientError(
        error_response={
            'Error': {
                'Code': 'ThrottlingException',
                'Message': 'Rate exceeded',
            }
        },
        operation_name='Converse',
    )
    
    bedrock_client.client.converse = MagicMock(side_effect=error)
    
    with pytest.raises(RateLimitError) as exc_info:
        await bedrock_client._generate_response(messages=sample_messages)
    
    assert "AWS Bedrock rate limit exceeded" in str(exc_info.value)


@pytest.mark.asyncio
async def test_generate_response_general_error(bedrock_client, sample_messages):
    """Test general error handling."""
    error = ClientError(
        error_response={
            'Error': {
                'Code': 'ValidationException',
                'Message': 'Invalid input',
            }
        },
        operation_name='Converse',
    )
    
    bedrock_client.client.converse = MagicMock(side_effect=error)
    
    with pytest.raises(Exception) as exc_info:
        await bedrock_client._generate_response(messages=sample_messages)
    
    assert "AWS Bedrock API error: ValidationException" in str(exc_info.value)


@pytest.mark.asyncio
async def test_generate_response_with_response_model(bedrock_client, sample_messages):
    """Test response generation with Pydantic model validation."""
    from pydantic import BaseModel
    
    class CapitalResponse(BaseModel):
        city: str
        country: str
        confidence: float
    
    mock_response = {
        'output': {
            'message': {
                'content': [{
                    'text': '{"city": "Paris", "country": "France", "confidence": 0.99}'
                }]
            }
        }
    }
    
    bedrock_client.client.converse = MagicMock(return_value=mock_response)
    
    result = await bedrock_client._generate_response(
        messages=sample_messages,
        response_model=CapitalResponse,
    )
    
    assert result == {
        "city": "Paris",
        "country": "France", 
        "confidence": 0.99,
    }


@pytest.mark.asyncio
async def test_clean_input(bedrock_client):
    """Test input cleaning functionality."""
    # Test with problematic characters
    dirty_input = "Hello\u200bWorld\u0000Test\u200c"
    clean = bedrock_client._clean_input(dirty_input)
    assert clean == "HelloWorldTest"
    
    # Test with valid special characters
    valid_input = "Hello\nWorld\tTest"
    clean = bedrock_client._clean_input(valid_input)
    assert clean == "Hello\nWorld\tTest"
