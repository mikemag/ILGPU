// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: Int32Shuffle.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using System;
using ILGPU;
using ILGPU.Runtime;

static class Kernels
{
    public static void Int32ShuffleKernel(
        Index1D index, ArrayView1D<int, Stride1D.Dense> data)
    {
        int lane = Warp.LaneIndex;
        data[index] = Warp.Shuffle(70_000 + lane, lane ^ 1);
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

        int width = accelerator.WarpSize;
        using var buffer = stream.Allocate1D<int>(width);
        buffer.MemSetToZero();
        stream.Launch((Index1D)width, index => Kernels.Int32ShuffleKernel(index, buffer.View));
        stream.Synchronize();

        var data = buffer.GetAsArray1D();
        for (int i = 0; i < data.Length; i++)
        {
            if (data[i] != 70_000 + (i ^ 1))
                throw new InvalidOperationException($"Lane {i} returned {data[i]}.");
        }
        Console.WriteLine("All lanes matched.");
    }
}
