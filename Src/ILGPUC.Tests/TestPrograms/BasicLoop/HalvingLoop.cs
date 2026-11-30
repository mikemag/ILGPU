// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: HalvingLoop.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using System;
using ILGPU;
using ILGPU.Runtime;

static class Kernels
{
    public static void HalvingLoopKernel(
        Index1D index, ArrayView1D<int, Stride1D.Dense> data, int n)
    {
        data[index] = 1;
        for (int offset = n; offset > 0; offset /= 2)
        {
            if (offset >= index.X)
                data[index] = 10 * data[index] + offset;
        }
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

        using var buffer = stream.Allocate1D<int>(4);
        foreach (int start in new[] { 8, 0 })
        {
            stream.Launch((Index1D)4, index =>
                Kernels.HalvingLoopKernel(index, buffer.View, start));
            stream.Synchronize();
            foreach (int value in buffer.GetAsArray1D())
                Console.WriteLine(value);
        }
    }
}
