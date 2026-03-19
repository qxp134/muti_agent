/**
 * Main Application Component
 *
 * Interview points:
 * 1. Component composition pattern
 * 2. State management with React hooks
 * 3. WebSocket integration for real-time updates
 * 4. Responsive layout with Tailwind CSS
 */

import { useState, useCallback, useRef, useMemo } from 'react';
import { FlowVisualization, ChatPanel, NodeDetails } from './components';
import { useWebSocket } from './hooks/useWebSocket';
import type { ChatMessage, NodeExecution, WSMessage, QueryResponse } from './types/agent';

// API base URL
const API_BASE = import.meta.env.VITE_API_URL || 'http://localhost:8000';
const WS_URL = API_BASE.replace(/^http/, 'ws');  // More robust regex replacement

// Request timeout in milliseconds (10 minutes for complex queries)
const REQUEST_TIMEOUT_MS = 600000;

// Generate unique ID
const generateId = () => `${Date.now().toString(36)}-${Math.random().toString(36).substring(2, 9)}`;

function App() {
  // Chat state
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [isLoading, setIsLoading] = useState(false);

  // Execution state
  const [nodeExecutions, setNodeExecutions] = useState<NodeExecution[]>([]);
  const [currentRoute, setCurrentRoute] = useState<string | undefined>();

  // Thread ID for session persistence
  const threadIdRef = useRef<string | null>(null);

  // Memoize WebSocket URL to prevent re-creation on every render
  const wsUrl = useMemo(() => `${WS_URL}/api/v1/ws/${generateId()}`, []);

  // WebSocket message handler
  const handleWSMessage = useCallback((message: WSMessage) => {
    console.log('[WS] Received:', message.type, message.data);

    switch (message.type) {
      case 'node_started':
        // Mark node as running
        setNodeExecutions((prev) => {
          const nodeName = message.data.node as string;
          const existing = prev.find((e) => e.node_name === nodeName);
          if (existing) {
            return prev.map((e) =>
              e.node_name === nodeName ? { ...e, status: 'running' as const } : e
            );
          }
          return [
            ...prev,
            {
              node_name: nodeName,
              start_time: Date.now(),
              end_time: 0,
              duration_ms: 0,
              status: 'running' as const,
              error_message: null,
              metadata: null,
            },
          ];
        });
        break;

      case 'node_completed':
        // Update node with completion data
        setNodeExecutions((prev) => {
          const nodeName = message.data.node as string;
          const duration = (message.data.duration_ms as number) || 0;
          const output = message.data.output as Record<string, unknown> | undefined;

          return prev.map((e) =>
            e.node_name === nodeName
              ? {
                  ...e,
                  end_time: Date.now(),
                  duration_ms: duration,
                  status: 'success' as const,
                  metadata: output || null,
                }
              : e
          );
        });
        break;

      case 'node_failed':
        // Mark node as failed
        setNodeExecutions((prev) => {
          const nodeName = message.data.node as string;
          const error = message.data.error as string;

          return prev.map((e) =>
            e.node_name === nodeName
              ? {
                  ...e,
                  end_time: Date.now(),
                  status: 'failed' as const,
                  error_message: error,
                }
              : e
          );
        });
        break;

      case 'final_result':
        setIsLoading(false);
        break;

      case 'error':
        setIsLoading(false);
        // Add error message to chat
        setMessages((prev) => [
          ...prev,
          {
            id: generateId(),
            role: 'system',
            content: `Error: ${message.data.error as string}`,
            timestamp: new Date(),
          },
        ]);
        break;
    }
  }, []);

  // WebSocket connection
  const { isConnected } = useWebSocket({
    url: wsUrl,
    onMessage: handleWSMessage,
    onConnect: () => console.log('[WS] Connected'),
    onDisconnect: () => console.log('[WS] Disconnected'),
  });

  // Send message handler
  const handleSendMessage = useCallback(
    async (content: string) => {
      // Add user message
      const userMessage: ChatMessage = {
        id: generateId(),
        role: 'user',
        content,
        timestamp: new Date(),
      };
      setMessages((prev) => [...prev, userMessage]);

      // Reset execution state
      setNodeExecutions([]);
      setIsLoading(true);

      // Create AbortController for timeout
      const controller = new AbortController();
      const timeoutId = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

      try {
        // Send HTTP request with timeout
        const response = await fetch(`${API_BASE}/api/v1/query`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            query: content,
            thread_id: threadIdRef.current,
          }),
          signal: controller.signal,
        });

        if (!response.ok) {
          throw new Error(`HTTP ${response.status}`);
        }

        const data: QueryResponse = await response.json();

        // Update thread ID
        if (data.thread_id) {
          threadIdRef.current = data.thread_id;
        }

        // Update execution state from response
        setNodeExecutions(data.node_executions);
        setCurrentRoute(data.route_decision || undefined);

        // Add assistant message
        const assistantMessage: ChatMessage = {
          id: generateId(),
          role: 'assistant',
          content: data.answer || 'Sorry, I could not generate an answer.',
          timestamp: new Date(),
          nodeExecutions: data.node_executions,
          sources: data.sources,
          qualityScore: data.quality_score || undefined,
        };
        setMessages((prev) => [...prev, assistantMessage]);

        // Handle approval required
        if (data.requires_approval) {
          const systemMessage: ChatMessage = {
            id: generateId(),
            role: 'system',
            content: 'Your answer requires approval. Please review and approve.',
            timestamp: new Date(),
          };
          setMessages((prev) => [...prev, systemMessage]);
        }
      } catch (error) {
        console.error('Query error:', error);
        const errorMessage: ChatMessage = {
          id: generateId(),
          role: 'system',
          content: error instanceof Error && error.name === 'AbortError'
            ? 'Request timed out. Please try again.'
            : `Failed to process query: ${error instanceof Error ? error.message : 'Unknown error'}`,
          timestamp: new Date(),
        };
        setMessages((prev) => [...prev, errorMessage]);
      } finally {
        clearTimeout(timeoutId);
        controller.abort();  // Clean up if still pending
        setIsLoading(false);
      }
    },
    []
  );

  return (
    <div className="h-screen flex flex-col bg-gray-50">
      {/* Header */}
      <header className="bg-white border-b px-6 py-4">
        <div className="flex items-center justify-between">
          <div>
            <h1 className="text-xl font-bold text-gray-900">
              Multi-Agent RAG System
            </h1>
            <p className="text-sm text-gray-500">
              Powered by LangGraph + React Flow
            </p>
          </div>
          <div className="flex items-center gap-4">
            {/* Connection Status */}
            <div className="flex items-center gap-2">
              <div
                className={`w-2 h-2 rounded-full ${
                  isConnected ? 'bg-green-500' : 'bg-red-500'
                }`}
              />
              <span className="text-xs text-gray-500">
                {isConnected ? 'Connected' : 'Disconnected'}
              </span>
            </div>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 flex overflow-hidden">
        {/* Left Panel - Chat */}
        <div className="w-1/3 border-r bg-white flex flex-col">
          <ChatPanel
            messages={messages}
            onSendMessage={handleSendMessage}
            isLoading={isLoading}
            className="flex-1"
          />
        </div>

        {/* Center Panel - Flow Visualization */}
        <div className="flex-1 relative">
          <FlowVisualization
            nodeExecutions={nodeExecutions}
            currentRoute={currentRoute}
            className="w-full h-full"
          />
        </div>

        {/* Right Panel - Node Details */}
        <div className="w-1/4 border-l bg-white overflow-y-auto">
          <div className="p-4 border-b bg-gray-50">
            <h2 className="font-semibold text-gray-900">Execution Details</h2>
          </div>
          <NodeDetails executions={nodeExecutions} />
        </div>
      </main>

      {/* Footer */}
      <footer className="bg-white border-t px-6 py-2 text-xs text-gray-500">
        <div className="flex items-center justify-between">
          <span>
            Trace ID: {(nodeExecutions[0]?.metadata as Record<string, unknown> | null)?.trace_id as string || 'N/A'}
          </span>
          <span>
            Iterations: {messages.filter((m) => m.role === 'assistant').length}
          </span>
        </div>
      </footer>
    </div>
  );
}

export default App;
