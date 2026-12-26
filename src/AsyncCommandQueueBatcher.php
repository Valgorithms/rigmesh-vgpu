<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Vgpu;

use Closure;
use InvalidArgumentException;

/**
 * Coalesces asynchronous compute/transfer commands into contiguous RM01-friendly batches,
 * flushing automatically on command count or payload byte thresholds, blocking reads,
 * barriers, or explicit flush().
 */
final class AsyncCommandQueueBatcher
{
    public const int MAX_BATCH_COMMANDS = 256;
    public const int MAX_BATCH_BYTES = 8_388_608;

    /** @var VirtualGpuPool|Closure|null */
    private readonly VirtualGpuPool|Closure|null $executor;

    /** @var list<array<string, mixed>> */
    private array $commands = [];
    private string $payloadBuffer = '';

    private int $queuedCommands = 0;
    private int $flushedCommands = 0;
    private int $flushedBatches = 0;
    private int $syncStalls = 0;
    private int $flushedBytes = 0;

    /**
     * @param VirtualGpuPool|(callable(string, string, string, list<array<string, mixed>>, string): array<string, mixed>)|null $executor
     */
    public function __construct(
        VirtualGpuPool|callable|null $executor = null,
        private readonly string $sessionId = 'default',
        private readonly string $queueId = 'queue-0',
        private readonly string $proxyApi = 'opencl',
        private readonly int $maxBatchCommands = self::MAX_BATCH_COMMANDS,
        private readonly int $maxBatchBytes = self::MAX_BATCH_BYTES,
    ) {
        if ($maxBatchCommands <= 0 || $maxBatchBytes <= 0) {
            throw new InvalidArgumentException('Batch thresholds must be positive.');
        }

        $this->executor = is_callable($executor) ? Closure::fromCallable($executor) : $executor;
    }

    /**
     * @return array<string, mixed>|null
     */
    public function enqueueWriteBuffer(string $handleId, int $offset, string $bytes, bool $blocking = false): ?array
    {
        if ($offset < 0) {
            throw new InvalidArgumentException('Write offset must be non-negative.');
        }

        $len = strlen($bytes);
        $payloadOffset = strlen($this->payloadBuffer);
        $this->payloadBuffer .= $bytes;

        $this->commands[] = [
            'op' => 'write_buffer',
            'handle_id' => $handleId,
            'offset' => $offset,
            'size' => $len,
            'payload_offset' => $payloadOffset,
            'payload_len' => $len,
        ];
        $this->queuedCommands++;

        if ($blocking) {
            return $this->flush(syncStall: true);
        }

        return $this->maybeAutoFlush();
    }

    /**
     * @return array<string, mixed>|null
     */
    public function enqueueCopyBuffer(
        string $srcHandleId,
        string $dstHandleId,
        int $srcOffset,
        int $dstOffset,
        int $size,
    ): ?array {
        if ($srcOffset < 0 || $dstOffset < 0 || $size < 0) {
            throw new InvalidArgumentException('Copy offsets and size must be non-negative.');
        }

        $this->commands[] = [
            'op' => 'copy_buffer',
            'src_handle_id' => $srcHandleId,
            'handle_id' => $dstHandleId,
            'src_offset' => $srcOffset,
            'dst_offset' => $dstOffset,
            'size' => $size,
        ];
        $this->queuedCommands++;

        return $this->maybeAutoFlush();
    }

    /**
     * @return array<string, mixed>|null
     */
    public function enqueueFillBuffer(string $handleId, int $offset, int $size, string $pattern): ?array
    {
        if ($offset < 0 || $size < 0 || $pattern === '') {
            throw new InvalidArgumentException('Fill offset/size must be non-negative and pattern non-empty.');
        }

        $patLen = strlen($pattern);
        $payloadOffset = strlen($this->payloadBuffer);
        $this->payloadBuffer .= $pattern;

        $this->commands[] = [
            'op' => 'fill_buffer',
            'handle_id' => $handleId,
            'offset' => $offset,
            'size' => $size,
            'payload_offset' => $payloadOffset,
            'payload_len' => $patLen,
        ];
        $this->queuedCommands++;

        return $this->maybeAutoFlush();
    }

    /**
     * @param list<int> $globalWorkSize
     * @param list<int>|null $localWorkSize
     * @param array<string|int, mixed> $args
     * @return array<string, mixed>|null
     */
    public function enqueueKernel(
        string $kernelId,
        array $globalWorkSize,
        ?array $localWorkSize = null,
        array $args = [],
        string $inlinePayload = '',
    ): ?array {
        if ($kernelId === '') {
            throw new InvalidArgumentException('kernelId must not be empty.');
        }

        $cmd = [
            'op' => 'ndrange_kernel',
            'kernel_id' => $kernelId,
            'global_work_size' => array_values($globalWorkSize),
            'local_work_size' => $localWorkSize !== null ? array_values($localWorkSize) : null,
            'args' => $args,
        ];

        if ($inlinePayload !== '') {
            $cmd['payload_offset'] = strlen($this->payloadBuffer);
            $cmd['payload_len'] = strlen($inlinePayload);
            $this->payloadBuffer .= $inlinePayload;
        }

        $this->commands[] = $cmd;
        $this->queuedCommands++;

        return $this->maybeAutoFlush();
    }

    /**
     * @return array<string, mixed>|null
     */
    public function enqueueReadBuffer(string $handleId, int $offset, int $size, bool $blocking = true): ?array
    {
        if ($offset < 0 || $size < 0) {
            throw new InvalidArgumentException('Read offset and size must be non-negative.');
        }

        $this->commands[] = [
            'op' => 'read_buffer',
            'handle_id' => $handleId,
            'offset' => $offset,
            'size' => $size,
        ];
        $this->queuedCommands++;

        if ($blocking) {
            return $this->flush(syncStall: true);
        }

        return $this->maybeAutoFlush();
    }

    /**
     * @return array<string, mixed>|null
     */
    public function enqueueBarrier(bool $blocking = false): ?array
    {
        $this->commands[] = ['op' => 'barrier'];
        $this->queuedCommands++;

        return $this->flush(syncStall: $blocking);
    }

    /**
     * @return array<string, mixed>|null
     */
    public function flush(bool $syncStall = false): ?array
    {
        if ($syncStall) {
            $this->syncStalls++;
        }

        if ($this->commands === []) {
            return null;
        }

        $commands = $this->commands;
        $payload = $this->payloadBuffer;
        $this->commands = [];
        $this->payloadBuffer = '';

        $cmdCount = count($commands);
        $this->flushedBatches++;
        $this->flushedCommands += $cmdCount;
        $this->flushedBytes += strlen($payload);

        if ($this->executor instanceof VirtualGpuPool) {
            return $this->executor->executeComputeBatch($this->sessionId, $commands, $payload);
        }

        if ($this->executor instanceof Closure) {
            return ($this->executor)($this->sessionId, $this->queueId, $this->proxyApi, $commands, $payload);
        }

        return [
            'ok' => true,
            'session_id' => $this->sessionId,
            'queue_id' => $this->queueId,
            'proxy_api' => $this->proxyApi,
            'executed_count' => $cmdCount,
            'roundtrips' => 1,
            'commands' => $commands,
            'payload' => $payload,
        ];
    }

    public function pendingCount(): int
    {
        return count($this->commands);
    }

    public function pendingBytes(): int
    {
        return strlen($this->payloadBuffer);
    }

    /**
     * @return array<string, int|float>
     */
    public function metrics(): array
    {
        $coalescedRatio = 0.0;
        if ($this->flushedCommands > 0 && $this->flushedBatches > 0) {
            $coalescedRatio = round(max(0.0, 1.0 - ($this->flushedBatches / $this->flushedCommands)), 6);
        }

        return [
            'queued_commands' => $this->queuedCommands,
            'flushed_batches' => $this->flushedBatches,
            'sync_stalls' => $this->syncStalls,
            'coalesced_ratio' => $coalescedRatio,
            'flushed_bytes' => $this->flushedBytes,
            'pending_commands' => count($this->commands),
            'pending_bytes' => strlen($this->payloadBuffer),
        ];
    }

    /**
     * @return array<string, mixed>|null
     */
    private function maybeAutoFlush(): ?array
    {
        if (count($this->commands) >= $this->maxBatchCommands || strlen($this->payloadBuffer) >= $this->maxBatchBytes) {
            return $this->flush(syncStall: false);
        }

        return null;
    }
}
