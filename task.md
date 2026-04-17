# create agentblit python sdk

## Features

1. This is an agentic sdk
2. User will be able to build llm agents using this sdk
3. Can work with any llm model, user need to just pass model name and api key. This should also work for ope router model
4. for tool listing use following api

curl --location 'https://localhost:3000/api/tools/list' \
--header 'X-API-Key: 4toC7TLQFZem605bs16m3RZFdYuCg846FTSxWrDjP44'

response:
{
"ok": true,
"tools": [
{
"name": "fastmcp_add",
"description": "Add two numbers",
"inputSchema": {
"type": "object",
"required": [
"a",
"b"
],
"properties": {
"a": {
"type": "integer",
"title": "A"
},
"b": {
"type": "integer",
"title": "B"
}
}
},
"outputSchema": {
"type": "object",
"title": "\_WrappedResult",
"required": [
"result"
],
"properties": {
"result": {
"type": "integer",
"title": "Result"
}
},
"x-fastmcp-wrap-result": true
},
"permissionMode": "always_allow"
},
{
"name": "gmail_search_emails",
"description": "Search the inbox using Gmail query syntax (e.g. 'from:alice subject:invoice is:unread').",
"inputSchema": {
"type": "object",
"required": [
"query"
],
"properties": {
"query": {
"type": "string",
"description": "Gmail search query string"
},
"max_results": {
"type": "number",
"description": "Maximum number of messages to return (default 10, max 50)"
},
"include_body": {
"type": "boolean",
"description": "Whether to include message body in results (default false)"
}
}
},
"permissionMode": "always_allow"
},
{
"name": "gmail_list_emails",
"description": "List recent emails from the inbox.",
"inputSchema": {
"type": "object",
"properties": {
"label": {
"type": "string",
"description": "Label to filter by, e.g. INBOX, SENT, UNREAD (default INBOX)"
},
"max_results": {
"type": "number",
"description": "Maximum number of messages to return (default 10)"
},
"include_body": {
"type": "boolean",
"description": "Whether to include message body in results (default false)"
}
}
},
"permissionMode": "always_allow"
},
{
"name": "gmail_get_email",
"description": "Get the full content of an email by its message ID.",
"inputSchema": {
"type": "object",
"required": [
"message_id"
],
"properties": {
"message_id": {
"type": "string",
"description": "Gmail message ID"
}
}
},
"permissionMode": "always_allow"
},
{
"name": "gmail_get_thread",
"description": "Get all messages in an email thread.",
"inputSchema": {
"type": "object",
"required": [
"thread_id"
],
"properties": {
"thread_id": {
"type": "string",
"description": "Gmail thread ID"
}
}
},
"permissionMode": "always_allow"
},
{
"name": "gmail_send_email",
"description": "Compose and send an email.",
"inputSchema": {
"type": "object",
"required": [
"to",
"subject",
"body"
],
"properties": {
"cc": {
"type": "string",
"description": "CC recipients, comma-separated"
},
"to": {
"type": "string",
"description": "Recipient email address(es), comma-separated"
},
"bcc": {
"type": "string",
"description": "BCC recipients, comma-separated"
},
"body": {
"type": "string",
"description": "Email body (plain text or HTML)"
},
"html": {
"type": "boolean",
"description": "Whether body is HTML (default false)"
},
"subject": {
"type": "string",
"description": "Email subject"
}
}
},
"permissionMode": "needs_approval"
},
{
"name": "gmail_reply_to_email",
"description": "Reply to an existing email thread.",
"inputSchema": {
"type": "object",
"required": [
"message_id",
"body"
],
"properties": {
"body": {
"type": "string",
"description": "Reply body"
},
"html": {
"type": "boolean",
"description": "Whether body is HTML (default false)"
},
"reply_all": {
"type": "boolean",
"description": "Whether to reply-all (default false)"
},
"message_id": {
"type": "string",
"description": "The message ID to reply to"
}
}
},
"permissionMode": "needs_approval"
},
{
"name": "gmail_create_draft",
"description": "Create a draft email (does not send).",
"inputSchema": {
"type": "object",
"required": [
"subject",
"body"
],
"properties": {
"to": {
"type": "string",
"description": "Recipient email address(es)"
},
"body": {
"type": "string",
"description": "Draft body"
},
"html": {
"type": "boolean",
"description": "Whether body is HTML (default false)"
},
"subject": {
"type": "string",
"description": "Email subject"
},
"reply_to_message_id": {
"type": "string",
"description": "Optional message ID to create a draft reply to"
}
}
},
"permissionMode": "always_allow"
},
{
"name": "gmail_trash_email",
"description": "Move an email to the trash.",
"inputSchema": {
"type": "object",
"required": [
"message_id"
],
"properties": {
"message_id": {
"type": "string",
"description": "Gmail message ID"
}
}
},
"permissionMode": "needs_approval"
}
]
}
Here based on permissionMode=needs_approval , user approval is needed

5. for tool execution use following api
   curl --location 'https://localhost:3000/api/tools/call' \
   --header 'Content-Type: application/json' \
   --header 'X-API-Key: 4toC7TLQFZem605bs16m3RZFdYuCg846FTSxWrDjP44' \
   --data '{
   "tool_calls": [
   {
   "id": "call_1",
   "type": "function",
   "function": {
   "name": "fastmcp_add",
   "arguments": "{\"a\":200,\"b\":30}"
   }
   }
   ]
   }'

response:
{
"ok": true,
"results": [
{
"tool_call_id": "call_1",
"ok": true,
"result": {
"content": [
{
"type": "text",
"text": "230"
}
],
"structuredContent": {
"result": 230
},
"isError": false
}
}
]
}

6. response should stream
7. maintain short term memory ie chat history in memory max 5 (configurable while initializing agent)
8. user can pass custom tool as well. (define a function in code and pass )
9. Add debugLog flag in agent init, if true log all llm and tool calls
10. agent initialization will also require system prompt

Non functional

1. Can use open ai base sdk for easy implementation
2. exteensible to use models from any provider with minimal changes
3. extensible to support audio/image
4. Focus on ease of use and simplicity
5. add default configurable timeout for llm and tool call
