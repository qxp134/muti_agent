/**
 * Type definitions for the Multi-Agent RAG System frontend
 *
 * These types mirror the backend API schemas for type safety.
 */

// Node execution status
export type NodeStatus = 'pending' | 'running' | 'success' | 'failed' | 'skipped';

// Single node execution record
export interface NodeExecution {
  node_name: string;
  start_time: number;
  end_time: number;
  duration_ms: number;
  status: NodeStatus;
  error_message: string | null;
  metadata: Record<string, unknown> | null;
}

// Retrieval result from various sources
export interface RetrievalResult {
  source: string;
  content: string;
  score: number | null;
  metadata: Record<string, unknown> | null;
}

// Query request
export interface QueryRequest {
  query: string;
  thread_id?: string;
  config?: Record<string, unknown>;
}

// Query response
export interface QueryResponse {
  answer: string | null;
  sources: string[];
  original_query: string;
  rewritten_query: string | null;
  route_decision: string | null;
  vector_results: RetrievalResult[];
  web_results: RetrievalResult[];
  kg_results: RetrievalResult[];
  quality_score: number | null;
  quality_feedback: string | null;
  iteration_count: number;
  trace_id: string;
  thread_id: string | null;
  node_executions: NodeExecution[];
  status: 'completed' | 'pending_approval' | 'failed';
  requires_approval: boolean;
  errors: string[];
}

// WebSocket message types
export type WSMessageType =
  | 'node_started'
  | 'node_completed'
  | 'node_failed'
  | 'quality_check'
  | 'approval_required'
  | 'final_result'
  | 'error';

// WebSocket message
export interface WSMessage {
  type: WSMessageType;
  trace_id: string;
  timestamp: string;
  data: Record<string, unknown>;
}

// Chat message for UI
export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant' | 'system';
  content: string;
  timestamp: Date;
  isLoading?: boolean;
  nodeExecutions?: NodeExecution[];
  sources?: string[];
  qualityScore?: number;
}

// Flow node for React Flow visualization
export interface FlowNode {
  id: string;
  type: string;
  position: { x: number; y: number };
  data: {
    label: string;
    status: NodeStatus;
    duration?: number;
    error?: string;
  };
}

// Flow edge for React Flow visualization
export interface FlowEdge {
  id: string;
  source: string;
  target: string;
  type?: string;
  animated?: boolean;
}
