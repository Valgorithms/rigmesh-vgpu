<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Vgpu;

final readonly class ShadowResource
{
    public function __construct(
        public string $handleId,
        public string $kind,
        public int $bytes,
        public string $sha256,
        public bool $dirty,
        public string $data,
    ) {
    }

    /**
     * @return array<string, mixed>
     */
    public function toSummary(): array
    {
        return [
            'handle_id' => $this->handleId,
            'kind' => $this->kind,
            'bytes' => $this->bytes,
            'sha256' => $this->sha256,
            'dirty' => $this->dirty,
        ];
    }
}
