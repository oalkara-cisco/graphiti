"""
Example of using Graphiti with AWS Bedrock LLM client.

This example demonstrates how to configure and use AWS Bedrock as the LLM provider
for Graphiti instead of OpenAI.

Requirements:
- AWS credentials configured via AWS CLI profile (aws configure)
- AWS_PROFILE environment variable set to your profile name
- Access to AWS Bedrock models in your region
- Install with: pip install "graphiti-core[bedrock]"
"""

import asyncio
import os
from typing import Any

from graphiti_core import Graphiti
from graphiti_core.llm_client import BedrockClient
from graphiti_core.llm_client.config import LLMConfig

# Ensure AWS_PROFILE is set
if not os.environ.get("AWS_PROFILE"):
    raise ValueError(
        "AWS_PROFILE environment variable must be set. "
        "Please run: export AWS_PROFILE=your-profile-name"
    )

# Set up AWS Bedrock configuration
# You can use environment variables or pass directly
BEDROCK_REGION = os.getenv("BEDROCK_REGION", "us-east-1")
BEDROCK_MODEL = os.getenv("BEDROCK_MODEL", "anthropic.claude-3-sonnet-20240229-v1:0")
BEDROCK_SMALL_MODEL = os.getenv("BEDROCK_SMALL_MODEL", "anthropic.claude-3-haiku-20240307-v1:0")

# Neo4j connection settings
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")


async def main():
    """Main function demonstrating Graphiti with AWS Bedrock."""
    
    # Create Bedrock LLM client
    llm_config = LLMConfig(
        model=BEDROCK_MODEL,
        small_model=BEDROCK_SMALL_MODEL,
        temperature=0.0,
        max_tokens=4096,
    )
    
    bedrock_client = BedrockClient(
        config=llm_config,
        region_name=BEDROCK_REGION,
        # AWS profile is loaded from AWS_PROFILE environment variable
        # You can also pass it explicitly:
        # aws_profile="your-profile-name",
    )
    
    # Initialize Graphiti with Bedrock client
    graphiti = Graphiti(
        uri=NEO4J_URI,
        user=NEO4J_USER,
        password=NEO4J_PASSWORD,
        llm_client=bedrock_client,
    )
    
    # Build indices
    await graphiti.build_indices_and_constraints()
    
    # Example 1: Add an episode
    episode_1 = await graphiti.add_episode(
        name="AWS Bedrock Integration",
        episode_body="""
        AWS Bedrock is a fully managed service that makes foundation models from 
        Amazon and third-party providers accessible through an API. It supports 
        models from Anthropic (Claude), AI21 Labs, Stability AI, and others.
        
        Graphiti now supports using AWS Bedrock as an LLM provider, allowing 
        users to leverage these foundation models for knowledge graph construction
        without relying on OpenAI.
        """,
        source_description="Documentation on AWS Bedrock integration",
    )
    
    print(f"Added episode: {episode_1.name}")
    
    # Example 2: Add another related episode
    episode_2 = await graphiti.add_episode(
        name="Model Selection in Bedrock",
        episode_body="""
        When using AWS Bedrock with Graphiti, you can choose from various models:
        - Claude 3 Sonnet: Good balance of performance and cost
        - Claude 3 Haiku: Faster and more cost-effective for simple tasks
        - Claude 3 Opus: Most capable but also most expensive
        
        The model is specified using the model ID format like:
        anthropic.claude-3-sonnet-20240229-v1:0
        """,
        source_description="Bedrock model selection guide",
    )
    
    print(f"Added episode: {episode_2.name}")
    
    # Search for nodes
    nodes = await graphiti.search_nodes(
        query="What LLM providers does Graphiti support?",
        limit=5,
    )
    
    print("\nFound nodes:")
    for node in nodes:
        print(f"- {node.name}: {node.summary}")
    
    # Close the connection
    await graphiti.close()


if __name__ == "__main__":
    asyncio.run(main())
