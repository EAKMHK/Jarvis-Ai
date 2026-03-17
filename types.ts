export interface SystemStats {
  cpuUsage: number;
  ramUsage: number;
  diskUsage: number;
  networkUp: number;
  networkDown: number;
  temperature: number;
}

export interface LogEntry {
  id: string;
  timestamp: Date;
  source: 'SYSTEM' | 'USER' | 'JARVIS' | 'TOOL';
  message: string;
  type: 'info' | 'success' | 'warning' | 'error';
}

export interface FileNode {
  id: string;
  name: string;
  type: 'file' | 'folder';
  content?: string;
  size?: string;
  modified: Date;
}

export interface AppState {
  isConnected: boolean;
  isListening: boolean;
  isSpeaking: boolean;
  volume: number;
  activeApp: string | null;
}
