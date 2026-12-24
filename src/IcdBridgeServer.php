<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Vgpu;

use React\EventLoop\Loop;
use React\EventLoop\LoopInterface;
use React\Socket\ConnectionInterface;
use React\Socket\SocketServer;
use Throwable;
use Valgorithms\Rigmesh\Protocol\Dto\VirtualGpuSessionState;
use Valgorithms\Rigmesh\Protocol\Framing\Frame;
use Valgorithms\Rigmesh\Protocol\Framing\FrameCodec;

/**
 * Authenticated loopback TCP (127.0.0.1) RM01 bridge so the native C11 Vulkan ICD proxy
 * can query pool state, open sessions, poll pending switches, and record/trigger live GPU
 * switches identically on Windows & Linux.
 */
final class IcdBridgeServer
{
    private readonly LoopInterface $loop;
    private readonly FrameCodec $codec;
    private ?SocketServer $server = null;

    public function __construct(
        private readonly VirtualGpuPool $pool,
        private readonly string $authToken,
        ?LoopInterface $loop = null,
        ?FrameCodec $codec = null,
    ) {
        $this->loop = $loop ?? Loop::get();
        $this->codec = $codec ?? new FrameCodec();
    }

    public function listen(string $uri = '127.0.0.1:0'): string
    {
        $server = new SocketServer($uri, [], $this->loop);
        $server->on('connection', function (ConnectionInterface $conn): void {
            $this->handleConnection($conn);
        });
        $this->server = $server;

        return (string) $server->getAddress();
    }

    public function address(): ?string
    {
        return $this->server !== null ? (string) $this->server->getAddress() : null;
    }

    public function close(): void
    {
        if ($this->server !== null) {
            $this->server->close();
            $this->server = null;
        }
    }

    private function handleConnection(ConnectionInterface $conn): void
    {
        $buffer = '';

        $conn->on('data', function (string $chunk) use ($conn, &$buffer): void {
            $buffer .= $chunk;
            try {
                $frames = $this->codec->drain($buffer);
            } catch (Throwable) {
                $conn->close();

                return;
            }

            foreach ($frames as $frame) {
                $reply = $this->handleFrame($frame);
                $conn->write($this->codec->encode($reply));
                if (($frame->header['op'] ?? '') === 'shutdown') {
                    $conn->end();
                    $this->close();
                    break;
                }
            }
        });
    }

    private function handleFrame(Frame $frame): Frame
    {
        $token = (string) ($frame->header['token'] ?? '');
        if ($this->authToken === '' || !hash_equals($this->authToken, $token)) {
            return new Frame(['ok' => false, 'error' => 'unauthorized']);
        }

        $op = (string) ($frame->header['op'] ?? '');
        try {
            return match ($op) {
                'pool_status' => new Frame([
                    'ok' => true,
                    'pool' => $this->pool->descriptor()->toArray(),
                ]),
                'open_session' => new Frame([
                    'ok' => true,
                    'session' => $this->getOrCreateSession(
                        sessionId: isset($frame->header['session_id']) ? (string) $frame->header['session_id'] : null,
                        applicationId: (string) ($frame->header['application_id'] ?? 'vulkan-app'),
                        antiCheatProtected: (bool) ($frame->header['anti_cheat_protected'] ?? false),
                    )->toArray(),
                ]),
                'poll_switch' => (function () use ($frame): Frame {
                    $sid = (string) ($frame->header['session_id'] ?? 'icd-default');
                    $state = $this->getOrCreateSession($sid, 'vulkan-icd', false);

                    return new Frame([
                        'ok' => true,
                        'session_id' => $state->sessionId,
                        'active_backend_key' => $state->activeBackendKey,
                        'switch_count' => $state->switchCount,
                    ]);
                })(),
                'switch_backend' => new Frame([
                    'ok' => true,
                    'migration' => $this->pool->switchBackendLive(
                        sessionId: (string) ($frame->header['session_id'] ?? ''),
                        targetBackendKey: (string) ($frame->header['target_backend_key'] ?? ''),
                        reason: (string) ($frame->header['reason'] ?? 'icd_live_switch'),
                    )->toArray(),
                ]),
                'shutdown' => new Frame(['ok' => true, 'stopping' => true]),
                default => new Frame(['ok' => false, 'error' => "unknown op: {$op}"]),
            };
        } catch (Throwable $e) {
            return new Frame(['ok' => false, 'error' => $e->getMessage()]);
        }
    }

    private function getOrCreateSession(?string $sessionId, string $applicationId, bool $antiCheatProtected): VirtualGpuSessionState
    {
        if ($sessionId !== null && $sessionId !== '') {
            try {
                return $this->pool->session($sessionId);
            } catch (Throwable) {
                return $this->pool->openSession($applicationId, $antiCheatProtected, $sessionId);
            }
        }

        return $this->pool->openSession($applicationId, $antiCheatProtected, null);
    }
}
