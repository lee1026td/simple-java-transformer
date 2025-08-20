package transformer.modules;

import datastruct.Matrix;
import net.normalizer.Normalizer;
import net.optimizer.Optimizer;

import java.util.function.Supplier;

public class Decoder {

    private Normalizer normalizer;
    private DecoderBlock[] decoderBlocks;

    public Decoder(int dModel,
                   int dFF,
                   int h,
                   double attnDropoutRate,
                   double dropoutRate,
                   Optimizer optimizer,
                   boolean useBias,
                   int decoderBlockNum,
                   Supplier<Normalizer> normalizer,
                   Supplier<Normalizer> blockNorm1,
                   Supplier<Normalizer> blockNorm2,
                   Supplier<Normalizer> blockNorm3) {
        this.normalizer = normalizer.get();
        decoderBlocks = new DecoderBlock[decoderBlockNum];

        for(int i=0;i<decoderBlockNum;i++) {
            decoderBlocks[i] = new DecoderBlock(
                    new MultiHeadAttentionBlock(dModel, h, attnDropoutRate, dropoutRate, optimizer, useBias),
                    new MultiHeadAttentionBlock(dModel, h, attnDropoutRate, dropoutRate, optimizer, useBias),
                    new FeedForwardBlock(dModel, dFF, dropoutRate, optimizer),
                    blockNorm1.get(),
                    blockNorm2.get(),
                    blockNorm3.get(),
                    dropoutRate
            );
        }
    }

    public Decoder(int dModel,
                   int dFF,
                   int h,
                   double attnDropoutRate,
                   double dropoutRate,
                   Optimizer optimizer,
                   boolean useBias,
                   int decoderBlockNum,
                   Supplier<Normalizer> normalizer) {
        this(dModel, dFF, h, attnDropoutRate, dropoutRate, optimizer, useBias, decoderBlockNum, normalizer, normalizer, normalizer, normalizer);
    }

    public Matrix forward(Matrix X, Matrix encoderOutput, Matrix sourceMask, Matrix targetMask, boolean training) {
        Matrix res = X;

        for(DecoderBlock layer : decoderBlocks) {
            res = layer.forward(res, encoderOutput, sourceMask, targetMask, training);
        }

        return normalizer.forward(res);
    }

    public DecoderBlock.Grad2 backward(Matrix dY) {
        Matrix dDecIn = normalizer.backward(dY);
        Matrix dEncOutSum = null;   // (seqLen_src, dModel)

        for(int i=decoderBlocks.length-1;i>=0;i--) {
            DecoderBlock.Grad2 g = decoderBlocks[i].backward(dDecIn);

            dDecIn = g.dX;          // Backpropagated to prev DecoderBlock

            // Accumulates all Cross-Attention Gradients
            if (dEncOutSum == null) dEncOutSum = g.dEncOut;
            else dEncOutSum.addInPlace(g.dEncOut);
        }

        return new DecoderBlock.Grad2(dDecIn, dEncOutSum);
    }

    public void update() {
        for(DecoderBlock layer : decoderBlocks) layer.update();
        normalizer.update();
    }
}
