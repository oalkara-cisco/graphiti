"""
Copyright 2024, Zep Software, Inc.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import json
import logging
import os
import typing
from typing import Any, Dict, List

import boto3
from botocore.exceptions import ClientError
from pydantic import BaseModel

from ..prompts.models import Message
from .client import LLMClient
from .config import DEFAULT_MAX_TOKENS, LLMConfig, ModelSize
from .errors import RateLimitError

logger = logging.getLogger(__name__)


class BedrockClient(LLMClient):
    """
    BedrockClient is a client class for interacting with AWS Bedrock's language models.

    This class extends the LLMClient and provides AWS Bedrock-specific implementation
    for creating completions using the Converse API.

    Attributes:
        client: The boto3 Bedrock Runtime client used to interact with the API.
        region_name: AWS region where Bedrock is available.
    """

    def __init__(
        self,
        config: LLMConfig | None = None,
        cache: bool = False,
        region_name: str | None = None,
        aws_profile: str | None = None,
    ):
        """
        Initialize the BedrockClient with the provided configuration.

        Args:
            config (LLMConfig | None): The configuration for the LLM client.
            cache (bool): Whether to use caching for responses. Defaults to False.
            region_name (str | None): AWS region name. If not provided, uses default from boto3.
            aws_profile (str | None): AWS profile name to use. If not provided, uses AWS_PROFILE env var.
        
        Raises:
            ValueError: If AWS_PROFILE is not set in environment and aws_profile is not provided.
        """
        super().__init__(config, cache)

        if config is None:
            config = LLMConfig()

        # Get AWS profile from parameter or environment
        profile = aws_profile or os.environ.get('AWS_PROFILE')
        if not profile:
            raise ValueError(
                "AWS_PROFILE environment variable must be set or aws_profile parameter must be provided "
                "when using AWS Bedrock. Please set AWS_PROFILE or configure your AWS credentials."
            )

        # Create boto3 session with the specified profile
        session = boto3.Session(profile_name=profile)
        
        # Create boto3 client from session
        client_kwargs = {}
        if region_name:
            client_kwargs['region_name'] = region_name

        self.client = session.client('bedrock-runtime', **client_kwargs)
        self.region_name = region_name or self.client.meta.region_name
        self.aws_profile = profile

    def _convert_messages_to_bedrock_format(self, messages: List[Message]) -> List[Dict[str, Any]]:
        """Convert Graphiti messages to Bedrock Converse API format."""
        bedrock_messages = []
        
        for msg in messages:
            role = 'user' if msg.role == 'user' else 'assistant'
            bedrock_message = {
                'role': role,
                'content': [
                    {
                        'text': msg.content
                    }
                ]
            }
            bedrock_messages.append(bedrock_message)
        
        return bedrock_messages

    def _extract_json_from_response(self, response_text: str) -> dict[str, Any]:
        """Extract JSON from the response text."""
        # Try to parse the entire response as JSON first
        try:
            return json.loads(response_text)
        except json.JSONDecodeError:
            pass
        
        # Look for JSON blocks in the text
        import re
        json_pattern = r'\{[\s\S]*\}'
        matches = re.findall(json_pattern, response_text)
        
        for match in matches:
            try:
                return json.loads(match)
            except json.JSONDecodeError:
                continue
        
        # If no valid JSON found, return the text wrapped in a result
        return {'result': response_text}

    async def _generate_response(
        self,
        messages: list[Message],
        response_model: type[BaseModel] | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        model_size: ModelSize = ModelSize.medium,
    ) -> dict[str, typing.Any]:
        """
        Generate a response using AWS Bedrock's Converse API.

        Args:
            messages: List of messages in the conversation.
            response_model: Optional Pydantic model for structured output.
            max_tokens: Maximum number of tokens to generate.
            model_size: Size of the model to use (small or medium).

        Returns:
            Dictionary containing the generated response.
        """
        # Select model based on size
        model = self.small_model if model_size == ModelSize.small else self.model
        
        # Convert messages to Bedrock format
        bedrock_messages = self._convert_messages_to_bedrock_format(messages)
        
        # Prepare inference configuration
        inference_config = {
            'maxTokens': max_tokens,
            'temperature': self.temperature,
        }
        
        try:
            # Make the API call
            response = self.client.converse(
                modelId=model,
                messages=bedrock_messages,
                inferenceConfig=inference_config,
            )
            
            # Extract the response content
            response_content = response['output']['message']['content'][0]['text']
            
            # Parse JSON from response
            result = self._extract_json_from_response(response_content)
            
            # If we have a response model, validate the response
            if response_model:
                try:
                    validated = response_model.model_validate(result)
                    return validated.model_dump()
                except Exception as e:
                    logger.error(f"Failed to validate response against model: {e}")
                    logger.debug(f"Raw response: {response_content}")
                    # Return the raw parsed result if validation fails
                    return result
            
            return result
            
        except ClientError as e:
            error_code = e.response['Error']['Code']
            error_message = e.response['Error']['Message']
            
            # Handle rate limiting
            if error_code == 'ThrottlingException':
                raise RateLimitError(f"AWS Bedrock rate limit exceeded: {error_message}")
            
            # Log the full error for debugging
            logger.error(f"AWS Bedrock API error: {error_code} - {error_message}")
            logger.debug(self._get_failed_generation_log(messages, None))
            
            # Re-raise the error
            raise Exception(f"AWS Bedrock API error: {error_code} - {error_message}") from e
        
        except Exception as e:
            logger.error(f"Unexpected error in Bedrock client: {str(e)}")
            logger.debug(self._get_failed_generation_log(messages, None))
            raise
