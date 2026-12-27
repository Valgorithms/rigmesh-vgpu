<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Vgpu;

use Valgorithms\Rigmesh\Protocol\Dto\DeviceInfo;
use Valgorithms\Rigmesh\Protocol\HostDomain;

final class PoolMember
{
    /** @var (callable(string, string): string)|null */
    private $executor;

    /**
     * @param (callable(string, string): string)|null $executor receives ($op, $payload) and returns output bytes
     */
    public function __construct(
        public readonly string $backendKey,
        public readonly DeviceInfo $device,
        public readonly ?string $peerId = null,
        public bool $healthy = true,
        public readonly float $weight = 1.0,
        public readonly bool $isLocal = true,
        ?callable $executor = null,
        public readonly ?string $hostDomain = null,
    ) {
        $this->executor = $executor;
    }

    public function effectiveHostDomain(): ?string
    {
        return HostDomain::normalize($this->hostDomain ?? $this->device->hostDomain);
    }

    public function hasExecutor(): bool
    {
        return $this->executor !== null;
    }

    public function execute(string $op, string $payload): string
    {
        if ($this->executor === null) {
            return $payload;
        }

        return ($this->executor)($op, $payload);
    }
}
