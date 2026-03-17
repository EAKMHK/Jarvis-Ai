import React, { useState, useEffect, useRef, useCallback } from 'react';
import { 
  Mic, MicOff, Terminal, Activity, FolderOpen, 
  Settings, Power, ShieldCheck, Cpu, MessageSquare,
  Eye, EyeOff, Monitor
} from 'lucide-react';
import { GoogleGenAI, LiveServerMessage, Modality, FunctionDeclaration, Type } from '@google/genai';

import { SystemStats, LogEntry, FileNode } from './types';
import { base64ToBytes, bytesToBase64, pcmToAudioBuffer, floatTo16BitPCM } from './utils/audio';
import AudioVisualizer from './components/AudioVisualizer';
import SystemDashboard from './components/SystemDashboard';
import { generateMockStats, initialFiles, searchWebSimulation } from './services/mockOS';

// --- Configuration ---
// Tools available to the AI
const tools: FunctionDeclaration[] = [
  {
    name: 'update_system_stats',
    description: 'Get current system resource usage (CPU, RAM, Temp).',
  },
  {
    name: 'create_file',
    description: 'Create a new file in the virtual file system.',
    parameters: {
      type: Type.OBJECT,
      properties: {
        filename: { type: Type.STRING },
        content: { type: Type.STRING }
      },
      required: ['filename', 'content']
    }
  },
  {
    name: 'open_application',
    description: 'Launch or focus a desktop application.',
    parameters: {
      type: Type.OBJECT,
      properties: {
        appName: { type: Type.STRING }
      },
      required: ['appName']
    }
  },
  {
    name: 'search_web',
    description: 'Perform a web search for information.',
    parameters: {
      type: Type.OBJECT,
      properties: {
        query: { type: Type.STRING }
      },
      required: ['query']
    }
  }
];

// Helper to convert blob to base64
const blobToBase64 = (blob: Blob): Promise<string> => {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onloadend = () => {
      const base64String = reader.result as string;
      // Remove data url prefix (e.g. "data:image/jpeg;base64,")
      const base64Data = base64String.split(',')[1];
      resolve(base64Data);
    };
    reader.onerror = reject;
    reader.readAsDataURL(blob);
  });
};

const App: React.FC = () => {
  // --- State ---
  const [apiKey, setApiKey] = useState(process.env.API_KEY || '');
  const [isConnected, setIsConnected] = useState(false);
  const [isSpeaking, setIsSpeaking] = useState(false); // Model is speaking
  const [logs, setLogs] = useState<LogEntry[]>([]);
  const [systemStats, setSystemStats] = useState<SystemStats>(generateMockStats());
  const [statsHistory, setStatsHistory] = useState<SystemStats[]>([generateMockStats()]);
  const [files, setFiles] = useState<FileNode[]>(initialFiles);
  const [activeTab, setActiveTab] = useState<'system' | 'files' | 'logs'>('system');
  const [micActive, setMicActive] = useState(false);
  const [isScreenSharing, setIsScreenSharing] = useState(false);

  // --- Refs ---
  const videoRef = useRef<HTMLVideoElement>(null);
  const screenCanvasRef = useRef<HTMLCanvasElement>(null);
  const audioContextRef = useRef<AudioContext | null>(null);
  const inputSourceRef = useRef<MediaStreamAudioSourceNode | null>(null);
  const processorRef = useRef<ScriptProcessorNode | null>(null);
  const sessionPromiseRef = useRef<Promise<any> | null>(null);
  const nextStartTimeRef = useRef<number>(0);
  const sourcesRef = useRef<Set<AudioBufferSourceNode>>(new Set());
  const screenIntervalRef = useRef<number | null>(null);
  const screenStreamRef = useRef<MediaStream | null>(null);

  // --- Helpers ---
  const addLog = (message: string, source: LogEntry['source'], type: LogEntry['type'] = 'info') => {
    setLogs(prev => [{
      id: Math.random().toString(36).substr(2, 9),
      timestamp: new Date(),
      source,
      message,
      type
    }, ...prev]);
  };

  // --- Core: Live API Connection ---
  const connectToGemini = async () => {
    if (!apiKey) {
      addLog('API Key missing', 'SYSTEM', 'error');
      return;
    }

    try {
      addLog('Initializing Neural Interface...', 'SYSTEM', 'info');
      const ai = new GoogleGenAI({ apiKey });
      
      // Audio Context Setup
      audioContextRef.current = new (window.AudioContext || (window as any).webkitAudioContext)({ sampleRate: 24000 });
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      
      const sessionPromise = ai.live.connect({
        model: 'gemini-2.5-flash-native-audio-preview-09-2025',
        config: {
          responseModalities: [Modality.AUDIO],
          systemInstruction: `You are JARVIS, a highly advanced AI desktop assistant. 
          Your tone is professional, concise, British, and helpful. 
          
          CAPABILITIES:
          1. You have access to the user's system stats, files, and applications via tools.
          2. VISUAL ACCESS: If the user enables "Vision" or "Screen Share", you will receive a video stream of their screen. You can analyze code, identify windows, descriptions images, or help debug errors visible on screen.
          
          PROTOCOL:
          - Always acknowledge commands briefly before executing.
          - If the user asks you to "look" at something, ensure they have enabled Vision mode.
          - Be strictly helpful and precise.`,
          tools: [{ functionDeclarations: tools }],
        },
        callbacks: {
          onopen: () => {
            setIsConnected(true);
            setMicActive(true);
            addLog('Connection Established. Audio Uplink Active.', 'JARVIS', 'success');
            
            // Setup Input Streaming
            const ctx = new (window.AudioContext || (window as any).webkitAudioContext)({ sampleRate: 16000 });
            const source = ctx.createMediaStreamSource(stream);
            // Using ScriptProcessor for simplicity in this sandbox, AudioWorklet is better for prod
            const processor = ctx.createScriptProcessor(4096, 1, 1);
            
            processor.onaudioprocess = (e) => {
              const inputData = e.inputBuffer.getChannelData(0);
              // Downsample/Convert to PCM
              const pcmData = floatTo16BitPCM(inputData);
              const pcmArray = new Uint8Array(pcmData);
              const base64Data = bytesToBase64(pcmArray);
              
              if (sessionPromiseRef.current) {
                sessionPromiseRef.current.then(session => {
                  session.sendRealtimeInput({
                    media: {
                      mimeType: 'audio/pcm;rate=16000',
                      data: base64Data
                    }
                  });
                });
              }
            };
            
            source.connect(processor);
            processor.connect(ctx.destination); // destination is mute, just needed for clock
            
            inputSourceRef.current = source;
            processorRef.current = processor;
          },
          onmessage: async (msg: LiveServerMessage) => {
            // 1. Handle Audio Output
            const audioData = msg.serverContent?.modelTurn?.parts?.[0]?.inlineData?.data;
            if (audioData) {
              setIsSpeaking(true);
              const ctx = audioContextRef.current;
              if (ctx) {
                const buffer = pcmToAudioBuffer(base64ToBytes(audioData).buffer, ctx);
                const source = ctx.createBufferSource();
                source.buffer = buffer;
                source.connect(ctx.destination);
                
                // Gapless playback logic
                const currentTime = ctx.currentTime;
                const startTime = Math.max(currentTime, nextStartTimeRef.current);
                source.start(startTime);
                nextStartTimeRef.current = startTime + buffer.duration;
                
                sourcesRef.current.add(source);
                source.onended = () => {
                  sourcesRef.current.delete(source);
                  if (sourcesRef.current.size === 0) setIsSpeaking(false);
                };
              }
            }

            // 2. Handle Tool Calls
            if (msg.toolCall) {
              for (const call of msg.toolCall.functionCalls) {
                addLog(`Executing: ${call.name}`, 'TOOL', 'warning');
                
                let result: any = { status: 'ok' };
                
                // Tool Logic
                switch(call.name) {
                  case 'update_system_stats':
                    const stats = generateMockStats();
                    setSystemStats(stats);
                    setStatsHistory(prev => [...prev.slice(-20), stats]);
                    result = stats;
                    break;
                  case 'create_file':
                    const newFile: FileNode = {
                      id: Math.random().toString(),
                      name: (call.args as any).filename || 'untitled.txt',
                      type: 'file',
                      content: (call.args as any).content,
                      size: '1KB',
                      modified: new Date()
                    };
                    setFiles(prev => [newFile, ...prev]);
                    addLog(`Created file: ${newFile.name}`, 'SYSTEM', 'success');
                    result = { created: true, path: `/home/user/${newFile.name}` };
                    setActiveTab('files');
                    break;
                  case 'open_application':
                     addLog(`Launching ${(call.args as any).appName}...`, 'SYSTEM', 'info');
                     result = { launched: true };
                     break;
                  case 'search_web':
                     const res = searchWebSimulation((call.args as any).query);
                     addLog(`Search result: ${res}`, 'SYSTEM', 'info');
                     result = { summary: res };
                     break;
                }

                // Send Response back to Model
                if (sessionPromiseRef.current) {
                  sessionPromiseRef.current.then(session => {
                    session.sendToolResponse({
                      functionResponses: {
                         id: call.id,
                         name: call.name,
                         response: { result }
                      }
                    });
                  });
                }
              }
            }
          },
          onclose: () => {
             setIsConnected(false);
             addLog('Connection Closed', 'SYSTEM', 'warning');
          },
          onerror: (err) => {
             console.error(err);
             addLog('Communication Error', 'SYSTEM', 'error');
          }
        }
      });
      
      sessionPromiseRef.current = sessionPromise;

    } catch (e) {
      console.error(e);
      addLog('Failed to Initialize', 'SYSTEM', 'error');
    }
  };

  const disconnect = () => {
    stopScreenShare();
    if (processorRef.current) processorRef.current.disconnect();
    if (inputSourceRef.current) inputSourceRef.current.disconnect();
    if (audioContextRef.current) audioContextRef.current.close();
    
    setIsConnected(false);
    setMicActive(false);
    addLog('System Shutdown Initiated.', 'SYSTEM', 'warning');
    window.location.reload(); 
  };

  // --- Screen Sharing Logic ---
  const toggleScreenShare = async () => {
    if (isScreenSharing) {
      stopScreenShare();
    } else {
      await startScreenShare();
    }
  };

  const startScreenShare = async () => {
    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getDisplayMedia) {
        addLog('Visual Access Module Not Found (Not Supported)', 'SYSTEM', 'error');
        return;
      }

      addLog('Requesting Visual Access...', 'SYSTEM', 'info');
      // Request standard HD, but we will downscale in the canvas to save bandwidth
      const stream = await navigator.mediaDevices.getDisplayMedia({ 
        video: {
          width: { ideal: 1280, max: 1920 },
          height: { ideal: 720, max: 1080 }
        }
      });
      
      screenStreamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        videoRef.current.play();
      }

      setIsScreenSharing(true);
      addLog('Visual Uplink Established.', 'SYSTEM', 'success');

      // Setup frame streaming loop
      const canvas = screenCanvasRef.current;
      const ctx = canvas?.getContext('2d');
      if (!canvas || !ctx) return;

      // Send a frame every 1000ms (1 FPS) to avoid network congestion
      screenIntervalRef.current = window.setInterval(async () => {
        if (!sessionPromiseRef.current || !videoRef.current) return;

        // Draw video frame to canvas - scaling down to 640x360 happens here due to canvas attrs
        ctx.drawImage(videoRef.current, 0, 0, canvas.width, canvas.height);
        
        // Convert to blob -> base64
        canvas.toBlob(async (blob) => {
          if (!blob) return;
          const base64Data = await blobToBase64(blob);

          sessionPromiseRef.current?.then(session => {
             // Only send if we are still connected
             if (!isConnected) return;
             
             try {
               session.sendRealtimeInput({
                  media: {
                    mimeType: 'image/jpeg',
                    data: base64Data
                  }
               });
             } catch (e) {
               console.error("Failed to send frame", e);
             }
          });
        }, 'image/jpeg', 0.5); // Quality 0.5 to reduce bandwidth

      }, 1000);

      // Handle stream stop from browser UI
      stream.getVideoTracks()[0].onended = () => {
        stopScreenShare();
      };

    } catch (err) {
      console.error(err);
      addLog('Visual Access Denied.', 'SYSTEM', 'error');
    }
  };

  const stopScreenShare = () => {
    if (screenIntervalRef.current) {
      clearInterval(screenIntervalRef.current);
      screenIntervalRef.current = null;
    }
    if (screenStreamRef.current) {
      screenStreamRef.current.getTracks().forEach(track => track.stop());
      screenStreamRef.current = null;
    }
    setIsScreenSharing(false);
    addLog('Visual Uplink Terminated.', 'SYSTEM', 'info');
  };

  // --- Effects ---
  // Auto-update stats every few seconds to simulate live monitoring
  useEffect(() => {
    const interval = setInterval(() => {
       const newStats = generateMockStats();
       setSystemStats(newStats);
       setStatsHistory(prev => [...prev.slice(-20), newStats]);
    }, 3000);
    return () => clearInterval(interval);
  }, []);


  // --- UI Render ---
  return (
    <div className="min-h-screen bg-black text-slate-200 flex flex-col overflow-hidden font-rajdhani">
      
      {/* Header / Navbar */}
      <header className="h-14 border-b border-slate-800 bg-slate-900/80 backdrop-blur-md flex items-center justify-between px-6 z-10">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-full bg-cyan-500/20 flex items-center justify-center border border-cyan-500/50 neon-border">
            <Activity size={18} className="text-cyan-400" />
          </div>
          <h1 className="text-xl font-bold tracking-widest text-white neon-text">JARVIS <span className="text-xs font-normal text-slate-400 ml-2">SYSTEM V4.5</span></h1>
        </div>
        
        <div className="flex items-center gap-4">
          <div className="flex items-center gap-2 px-3 py-1 bg-slate-800 rounded-full border border-slate-700">
            <ShieldCheck size={14} className="text-emerald-400" />
            <span className="text-xs font-mono text-emerald-400">SECURE ENCLAVE</span>
          </div>
          {isConnected ? (
             <button onClick={disconnect} className="p-2 hover:bg-red-500/20 rounded-full text-red-400 transition-colors">
               <Power size={20} />
             </button>
          ) : (
             <div className="text-xs text-slate-500">OFFLINE</div>
          )}
        </div>
      </header>

      {/* Main Grid */}
      <main className="flex-1 grid grid-cols-12 gap-0 overflow-hidden relative">
        
        {/* Left Sidebar: Navigation */}
        <div className="col-span-1 border-r border-slate-800 bg-slate-900/50 flex flex-col items-center py-6 gap-6 z-10">
          <button 
            onClick={() => setActiveTab('system')}
            className={`p-3 rounded-xl transition-all ${activeTab === 'system' ? 'bg-cyan-500/20 text-cyan-400 neon-border' : 'text-slate-500 hover:text-slate-300'}`}
          >
            <Cpu size={24} />
          </button>
          <button 
             onClick={() => setActiveTab('files')}
             className={`p-3 rounded-xl transition-all ${activeTab === 'files' ? 'bg-cyan-500/20 text-cyan-400 neon-border' : 'text-slate-500 hover:text-slate-300'}`}
          >
            <FolderOpen size={24} />
          </button>
           <button 
             onClick={() => setActiveTab('logs')}
             className={`p-3 rounded-xl transition-all ${activeTab === 'logs' ? 'bg-cyan-500/20 text-cyan-400 neon-border' : 'text-slate-500 hover:text-slate-300'}`}
          >
            <Terminal size={24} />
          </button>
        </div>

        {/* Center: Content Area */}
        <div className="col-span-7 bg-slate-950/80 p-6 overflow-y-auto relative">
           {/* Animated Background Grid */}
           <div className="absolute inset-0 bg-[linear-gradient(to_right,#1e293b_1px,transparent_1px),linear-gradient(to_bottom,#1e293b_1px,transparent_1px)] bg-[size:40px_40px] opacity-[0.05] pointer-events-none"></div>
           <div className="absolute inset-0 bg-[url('https://grainy-gradients.vercel.app/noise.svg')] opacity-10 pointer-events-none"></div>
           
           {activeTab === 'system' && (
             <div className="h-full flex flex-col gap-6 relative z-10">
                <h2 className="text-lg font-semibold text-cyan-400 flex items-center gap-2">
                  <Activity size={18}/> SYSTEM MONITORING
                </h2>
                <div className="h-64">
                   <SystemDashboard stats={systemStats} history={statsHistory} />
                </div>
                
                {/* Simulated Desktop Actions */}
                <h3 className="text-sm font-bold text-slate-500 mt-2 uppercase tracking-widest">Available Nodes</h3>
                <div className="grid grid-cols-3 gap-4">
                  {['Outlook', 'VS Code', 'Chrome', 'Spotify', 'Terminal', 'Discord', 'Docker', 'Figma', 'Notion'].map(app => (
                    <button key={app} className="bg-slate-900/50 hover:bg-cyan-900/20 border border-slate-800 hover:border-cyan-500/50 p-4 rounded-lg transition-all text-left group">
                      <span className="block text-sm font-bold text-slate-300 group-hover:text-cyan-300">{app}</span>
                      <span className="text-[10px] text-slate-500 group-hover:text-cyan-500/50">IDLE - WAITING</span>
                    </button>
                  ))}
                </div>
             </div>
           )}

           {activeTab === 'files' && (
             <div className="h-full relative z-10">
                <h2 className="text-lg font-semibold text-cyan-400 flex items-center gap-2 mb-4">
                  <FolderOpen size={18}/> FILE SYSTEM ACCESS
                </h2>
                <div className="bg-slate-900/50 border border-slate-800 rounded-lg overflow-hidden">
                  <table className="w-full text-left text-sm">
                    <thead className="bg-slate-800 text-slate-400">
                      <tr>
                        <th className="p-3">Name</th>
                        <th className="p-3">Type</th>
                        <th className="p-3">Modified</th>
                      </tr>
                    </thead>
                    <tbody>
                      {files.map((file) => (
                        <tr key={file.id} className="border-b border-slate-800 hover:bg-slate-800/50 transition-colors">
                          <td className="p-3 font-mono flex items-center gap-2 text-slate-200">
                             {file.type === 'folder' ? <FolderOpen size={14} className="text-yellow-500"/> : <MessageSquare size={14} className="text-blue-400"/>}
                             {file.name}
                          </td>
                          <td className="p-3 text-slate-500 uppercase">{file.type}</td>
                          <td className="p-3 text-slate-500">{file.modified.toLocaleTimeString()}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <div className="mt-4 p-4 border border-dashed border-slate-700 rounded-lg text-center text-slate-500 text-xs">
                   Files created by JARVIS are stored in virtual memory session.
                </div>
             </div>
           )}

           {activeTab === 'logs' && (
             <div className="h-full flex flex-col relative z-10">
                <h2 className="text-lg font-semibold text-cyan-400 flex items-center gap-2 mb-4">
                  <Terminal size={18}/> KERNEL LOGS
                </h2>
                <div className="flex-1 bg-black/80 border border-slate-800 rounded-lg p-4 font-mono text-xs overflow-y-auto shadow-inner shadow-slate-900">
                  {logs.map((log) => (
                    <div key={log.id} className="mb-2 font-mono">
                      <span className="text-slate-600 mr-2">[{log.timestamp.toLocaleTimeString()}]</span>
                      <span className={`mr-2 font-bold ${log.source === 'JARVIS' ? 'text-cyan-400' : log.source === 'TOOL' ? 'text-purple-400' : 'text-yellow-400'}`}>
                        {log.source}:
                      </span>
                      <span className={log.type === 'error' ? 'text-red-500' : 'text-slate-300'}>{log.message}</span>
                    </div>
                  ))}
                  {logs.length === 0 && <div className="text-slate-700 italic">Waiting for system events...</div>}
                </div>
             </div>
           )}
        </div>

        {/* Right Sidebar: Jarvis Interface */}
        <div className="col-span-4 bg-slate-900/30 border-l border-slate-800 flex flex-col relative backdrop-blur-sm">
           
           {/* Visualizer Section */}
           <div className="h-1/2 relative flex items-center justify-center border-b border-slate-800 p-8">
              <div className="absolute top-4 left-4 right-4 flex justify-between">
                <div className="text-xs font-mono text-cyan-500/70 border border-cyan-500/30 px-2 py-1 rounded bg-black/40">
                  STATUS: {isConnected ? (isSpeaking ? 'SPEAKING' : 'LISTENING') : 'STANDBY'}
                </div>
                {isConnected && (
                  <button 
                    onClick={toggleScreenShare}
                    className={`flex items-center gap-2 px-2 py-1 rounded border text-[10px] font-bold tracking-wider transition-all ${isScreenSharing ? 'bg-red-500/10 text-red-400 border-red-500/50 animate-pulse' : 'bg-slate-800 text-slate-400 border-slate-700 hover:text-white'}`}
                  >
                    {isScreenSharing ? <Eye size={12}/> : <Monitor size={12}/>}
                    {isScreenSharing ? 'VISION ACTIVE' : 'CONNECT VISION'}
                  </button>
                )}
              </div>
              
              <div className="w-64 h-64 relative">
                <AudioVisualizer isActive={isConnected} isSpeaking={isSpeaking} />
                {isScreenSharing && (
                  <div className="absolute top-1/2 left-1/2 transform -translate-x-1/2 -translate-y-1/2 w-16 h-16 rounded-full border border-red-500/30 flex items-center justify-center pointer-events-none">
                     <div className="w-1 h-1 bg-red-500 rounded-full animate-ping"></div>
                  </div>
                )}
              </div>

              {!isConnected && (
                 <div className="absolute inset-0 flex items-center justify-center bg-black/60 backdrop-blur-sm z-20">
                    <button 
                      onClick={connectToGemini}
                      className="px-8 py-3 bg-cyan-600 hover:bg-cyan-500 text-white font-bold tracking-widest rounded-sm border border-cyan-400 neon-border transition-all transform hover:scale-105"
                    >
                      INITIALIZE SYSTEM
                    </button>
                 </div>
              )}
           </div>

           {/* Transcript / Quick Actions */}
           <div className="h-1/2 p-6 flex flex-col gap-4">
              <h3 className="text-sm font-semibold text-slate-400 uppercase tracking-wider flex items-center gap-2">
                 Manual Override <span className="h-px bg-slate-700 flex-1"></span>
              </h3>
              
              <div className="grid grid-cols-2 gap-3">
                 <button className="bg-slate-800/50 p-3 rounded hover:bg-slate-700/80 text-xs text-left border border-slate-700 hover:border-cyan-500/30 flex flex-col gap-1 transition-all group">
                    <span className="text-cyan-400 font-bold group-hover:text-cyan-300">SCAN SYSTEM</span>
                    <span className="text-slate-500">Full diagnostics</span>
                 </button>
                 <button className="bg-slate-800/50 p-3 rounded hover:bg-slate-700/80 text-xs text-left border border-slate-700 hover:border-cyan-500/30 flex flex-col gap-1 transition-all group">
                    <span className="text-cyan-400 font-bold group-hover:text-cyan-300">DEFRAG MEM</span>
                    <span className="text-slate-500">Optimize cache</span>
                 </button>
                 <button className="bg-slate-800/50 p-3 rounded hover:bg-slate-700/80 text-xs text-left border border-slate-700 hover:border-cyan-500/30 flex flex-col gap-1 transition-all group">
                    <span className="text-cyan-400 font-bold group-hover:text-cyan-300">GHOST PROTOCOL</span>
                    <span className="text-slate-500">VPN / Proxy</span>
                 </button>
                 <button className="bg-slate-800/50 p-3 rounded hover:bg-slate-700/80 text-xs text-left border border-slate-700 hover:border-cyan-500/30 flex flex-col gap-1 transition-all group">
                    <span className="text-cyan-400 font-bold group-hover:text-cyan-300">LOCKDOWN</span>
                    <span className="text-slate-500">Secure terminal</span>
                 </button>
              </div>

              <div className="mt-auto bg-slate-800/30 p-4 rounded border border-slate-800">
                <div className="flex justify-between items-center mb-2">
                   <p className="text-[10px] text-slate-400 font-mono uppercase">Input Gain</p>
                   <p className="text-[10px] text-slate-400 font-mono uppercase">{isScreenSharing ? 'Video: ON' : 'Video: OFF'}</p>
                </div>
                <div className="flex items-center gap-3">
                  <Mic size={16} className={micActive ? 'text-cyan-400' : 'text-slate-600'} />
                  <div className="flex-1 h-1 bg-slate-700 rounded-full overflow-hidden">
                    <div className={`h-full bg-cyan-400 w-3/4 ${micActive ? 'animate-pulse' : ''}`}></div>
                  </div>
                </div>
              </div>
           </div>
        </div>

      </main>

      {/* Footer */}
      <footer className="h-8 bg-slate-950 border-t border-slate-800 flex items-center justify-between px-4 text-[10px] text-slate-500 font-mono z-10">
         <span>CPU: {systemStats.cpuUsage}% | MEM: {systemStats.ramUsage}% | NET: {systemStats.networkDown}Mbps</span>
         <span className="flex items-center gap-2">
            <span className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse"></span>
            SECURE CONNECTION | ENCRYPTED | 48ms LATENCY
         </span>
      </footer>

      {/* Hidden Media Elements */}
      <video ref={videoRef} className="hidden" autoPlay playsInline muted />
      <canvas ref={screenCanvasRef} className="hidden" width={640} height={360} />
    </div>
  );
};

export default App;