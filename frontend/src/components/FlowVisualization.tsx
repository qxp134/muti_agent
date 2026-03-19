/**
 * Agent Workflow Visualization using React Flow
 *
 * Interview points:
 * 1. React Flow for visualizing state machine workflows
 * 2. Custom node rendering based on execution status
 * 3. Real-time updates via WebSocket
 * 4. Animated edges for active transitions
 */

import { useEffect, useMemo } from 'react';
import {
  ReactFlow,
  Background,
  Controls,
  MiniMap,
  useNodesState,
  useEdgesState,
  type Node,
  type Edge,
  MarkerType,
  Position,
} from '@xyflow/react';
import '@xyflow/react/dist/style.css';

import type { NodeExecution, NodeStatus } from '../types/agent';

// Node position configuration (static layout)
const NODE_POSITIONS: Record<string, { x: number; y: number }> = {
  start: { x: 100, y: 200 },
  query_rewriter: { x: 300, y: 200 },
  router: { x: 500, y: 200 },
  vector_retriever: { x: 700, y: 100 },
  web_searcher: { x: 700, y: 200 },
  kg_query: { x: 700, y: 300 },
  synthesizer: { x: 900, y: 200 },
  quality_checker: { x: 1100, y: 200 },
  human_approval: { x: 1300, y: 200 },
  end: { x: 1500, y: 200 },
};

// Node labels
const NODE_LABELS: Record<string, string> = {
  start: 'Start',
  query_rewriter: 'Query Rewriter',
  router: 'Router',
  vector_retriever: 'Vector Retriever',
  web_searcher: 'Web Searcher',
  kg_query: 'Knowledge Graph',
  synthesizer: 'Synthesizer',
  quality_checker: 'Quality Checker',
  human_approval: 'Human Approval',
  end: 'End',
};

// Status colors
const STATUS_COLORS: Record<NodeStatus, string> = {
  pending: '#94a3b8',
  running: '#3b82f6',
  success: '#22c55e',
  failed: '#ef4444',
  skipped: '#d1d5db',
};

interface CustomNodeData extends Record<string, unknown> {
  label: string;
  status: NodeStatus;
  duration?: number;
  error?: string;
}

// Custom Node Component
function CustomNode({ data }: { data: CustomNodeData }) {
  const bgColor = STATUS_COLORS[data.status];

  return (
    <div
      className={`px-4 py-2 rounded-lg shadow-md border-2 transition-all duration-300 ${
        data.status === 'running' ? 'animate-pulse' : ''
      }`}
      style={{
        backgroundColor: `${bgColor}20`,
        borderColor: bgColor,
      }}
    >
      <div className="flex items-center gap-2">
        <div
          className="w-3 h-3 rounded-full"
          style={{ backgroundColor: bgColor }}
        />
        <span className="font-medium text-sm whitespace-nowrap">
          {data.label}
        </span>
      </div>
      {data.duration !== undefined && (
        <div className="text-xs text-gray-500 mt-1">
          {data.duration.toFixed(0)}ms
        </div>
      )}
      {data.error && (
        <div className="text-xs text-red-500 mt-1 max-w-48 truncate">
          {data.error}
        </div>
      )}
    </div>
  );
}

// Node types for React Flow
const nodeTypes = {
  custom: CustomNode,
};

interface FlowVisualizationProps {
  nodeExecutions: NodeExecution[];
  currentRoute?: string;
  className?: string;
}

export function FlowVisualization({
  nodeExecutions,
  className = '',
}: FlowVisualizationProps) {
  // Build status map from executions
  const statusMap = useMemo(() => {
    const map: Record<string, NodeStatus> = {};
    for (const exec of nodeExecutions) {
      map[exec.node_name] = exec.status;
    }
    return map;
  }, [nodeExecutions]);

  // Build duration map from executions
  const durationMap = useMemo(() => {
    const map: Record<string, number> = {};
    for (const exec of nodeExecutions) {
      map[exec.node_name] = exec.duration_ms;
    }
    return map;
  }, [nodeExecutions]);

  // Build error map from executions
  const errorMap = useMemo(() => {
    const map: Record<string, string> = {};
    for (const exec of nodeExecutions) {
      if (exec.error_message) {
        map[exec.node_name] = exec.error_message;
      }
    }
    return map;
  }, [nodeExecutions]);

  // Create nodes
  const initialNodes: Node[] = useMemo(() => {
    return Object.entries(NODE_POSITIONS).map(([id, position]) => ({
      id,
      type: 'custom',
      position,
      data: {
        label: NODE_LABELS[id] || id,
        status: statusMap[id] || 'pending',
        duration: durationMap[id],
        error: errorMap[id],
      } as CustomNodeData,
      sourcePosition: Position.Right,
      targetPosition: Position.Left,
    }));
  }, [statusMap, durationMap, errorMap]);

  // Create edges
  const initialEdges: Edge[] = useMemo(() => {
    const baseEdges = [
      { id: 'e-start-qr', source: 'start', target: 'query_rewriter' },
      { id: 'e-qr-router', source: 'query_rewriter', target: 'router' },
      { id: 'e-router-vector', source: 'router', target: 'vector_retriever' },
      { id: 'e-router-web', source: 'router', target: 'web_searcher' },
      { id: 'e-router-kg', source: 'router', target: 'kg_query' },
      { id: 'e-vector-synth', source: 'vector_retriever', target: 'synthesizer' },
      { id: 'e-web-synth', source: 'web_searcher', target: 'synthesizer' },
      { id: 'e-kg-synth', source: 'kg_query', target: 'synthesizer' },
      { id: 'e-synth-qc', source: 'synthesizer', target: 'quality_checker' },
      { id: 'e-qc-human', source: 'quality_checker', target: 'human_approval' },
      { id: 'e-human-end', source: 'human_approval', target: 'end' },
    ];

    return baseEdges.map((edge) => ({
      ...edge,
      animated: false,
      markerEnd: {
        type: MarkerType.ArrowClosed,
        color: '#94a3b8',
      },
      style: { stroke: '#94a3b8', strokeWidth: 2 },
    }));
  }, []);

  const [nodes, setNodes] = useNodesState(initialNodes);
  const [edges] = useEdgesState(initialEdges);

  // Update nodes when executions change
  useEffect(() => {
    setNodes(initialNodes);
  }, [initialNodes, setNodes]);

  return (
    <div className={`w-full h-full ${className}`}>
      <ReactFlow
        nodes={nodes}
        edges={edges}
        nodeTypes={nodeTypes}
        fitView
        fitViewOptions={{ padding: 0.2 }}
        minZoom={0.5}
        maxZoom={1.5}
        attributionPosition="bottom-left"
      >
        <Background color="#e2e8f0" gap={20} />
        <Controls />
        <MiniMap
          nodeColor={(node) => {
            const status = (node.data as CustomNodeData | undefined)?.status || 'pending';
            return STATUS_COLORS[status];
          }}
          maskColor="rgba(0, 0, 0, 0.1)"
        />
      </ReactFlow>

      {/* Legend */}
      <div className="absolute bottom-4 right-4 bg-white rounded-lg shadow-lg p-3 text-xs">
        <div className="font-semibold mb-2">Status Legend</div>
        <div className="flex flex-col gap-1">
          {Object.entries(STATUS_COLORS).map(([status, color]) => (
            <div key={status} className="flex items-center gap-2">
              <div
                className="w-3 h-3 rounded-full"
                style={{ backgroundColor: color }}
              />
              <span className="capitalize">{status}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
