import boto3
import json
from botocore.config import Config

bedrock_runtime = boto3.client(
    'bedrock-runtime',
    region_name='us-east-1',
    config=Config(
        connect_timeout=3600,
        read_timeout=3600,
        retries={'max_attempts': 1}
    )
)

bedrock_agent = boto3.client(
    'bedrock-agent-runtime',
    region_name='us-east-1'
)

def lambda_handler(event, context):
    try:
        prompt = event.get('queryStringParameters', {}).get('prompt')
        
        if not prompt:
            return {
                'statusCode': 400,
                'headers': {
                    'Access-Control-Allow-Origin': '*',
                    'Content-Type': 'application/json'
                },
                'body': json.dumps({'error': 'Missing prompt parameter'})
            }

        kb_response = bedrock_agent.retrieve_and_generate(
            input={'text': prompt},
            retrieveAndGenerateConfiguration={
                'type': 'KNOWLEDGE_BASE',
                'knowledgeBaseConfiguration': {
                    'knowledgeBaseId': '4EYXPETLEU',
                    'modelArn': 'arn:aws:bedrock:us-east-1::foundation-model/amazon.nova-pro-v1:0'
                }
            }
        )
        
        print("KB Response:", json.dumps(kb_response, indent=2, default=str))
        
        generated_text = kb_response['output']['text']
        
        return {
            'statusCode': 200,
            'headers': {
                'Access-Control-Allow-Origin': '*',
                'Content-Type': 'application/json'
            },
            'body': json.dumps({
                'result': generated_text,
                'metadata': {
                    'model': 'amazon.nova-pro-v1:0'
                }
            })
        }

    except Exception as e:
        return {
            'statusCode': 500,
            'headers': {
                'Access-Control-Allow-Origin': '*',
                'Content-Type': 'application/json'
            },
            'body': json.dumps({
                'error': str(e),
                'message': 'Internal server error'
            })
        }
