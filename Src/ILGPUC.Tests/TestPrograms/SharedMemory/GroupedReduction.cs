// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: GroupedReduction.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using System;
using ILGPU;
using ILGPU.Runtime;

static class Kernels
{
    public static void SumEight(
        ArrayView1D<int, Stride1D.Dense> input,
        ArrayView1D<int, Stride1D.Dense> partials, int length)
    {
        int index = (int)Grid.GlobalThreadIndex;
        int lane = index % 8;
        var scratch = Group.GetSharedMemory<int>(8);
        scratch[lane] = index < length ? input[index] : 0;
        Group.Barrier();

        for (int offset = 4; offset > 0; offset /= 2)
        {
            if (lane < offset)
                scratch[lane] += scratch[lane + offset];
            Group.Barrier();
        }
        if (lane == 0)
            partials[index / 8] = scratch[0];
    }
}

static class Program
{
    static void Main()
    {
        using var context = Context.Create(b => b.Default());
        using var accelerator = context.GetPreferredDevice(preferCPU: true)
            .CreateAccelerator(context);
        var stream = accelerator.DefaultStream;
        var values = new int[19];
        for (int i = 0; i < values.Length; i++)
            values[i] = i + 1;

        using var input = stream.Allocate1D(values);
        using var partials = stream.Allocate1D<int>(3);
        partials.MemSetToZero();
        var config = new KernelConfig(3, 8);
        stream.Launch(in config, index =>
            Kernels.SumEight(input.View, partials.View, values.Length));
        stream.Synchronize();

        foreach (int partial in partials.GetAsArray1D())
            Console.WriteLine(partial);
    }
}
