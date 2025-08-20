package transformer;

import datastruct.Matrix;
import transformer.modules.Decoder;
import transformer.modules.DecoderBlock;
import transformer.modules.Encoder;
import transformer.modules.embeddings.PositionalEncoding;
import transformer.modules.embeddings.TokenEmbeddings;
import net.Network;

public class Transformer {

    private Encoder encoder;
    private Decoder decoder;
    private TokenEmbeddings sourceEmbeddings, targetEmbeddings;
    private PositionalEncoding sourcePosEncoding, targetPosEncoding;
    private Network projectionLayer;

    private Matrix srcEmbPos, tgtEmbPos, encoderOut, decoderOut, logits;

    private int[] sourceIds;
    private int[] targetIds;

    private static final int PAD = 0;

    public Transformer(Encoder encoder,
                       Decoder decoder,
                       TokenEmbeddings sourceEmbeddings,
                       TokenEmbeddings targetEmbeddings,
                       PositionalEncoding sourcePosEncoding,
                       PositionalEncoding targetPosEncoding,
                       Network projectionLayer) {
        this.encoder = encoder;
        this.decoder = decoder;
        this.sourceEmbeddings = sourceEmbeddings;
        this.targetEmbeddings = targetEmbeddings;
        this.sourcePosEncoding = sourcePosEncoding;
        this.targetPosEncoding = targetPosEncoding;
        this.projectionLayer = projectionLayer;
    }

    public Matrix forward(int[] sourceIds,
                          int[] targetIds,
                          Matrix encSelfMask,
                          Matrix decSelfMask,
                          Matrix crossMask,
                          boolean training) {
        this.sourceIds = sourceIds;
        this.targetIds = targetIds;

        // Source Token Embeddings + Positional Encoding
        Matrix srcEmb = sourceEmbeddings.embedSequence(sourceIds);
        srcEmbPos = sourcePosEncoding.forward(srcEmb, training);

        // Encoder Forward
        encoderOut = encoder.forward(srcEmbPos, encSelfMask, training);

        // Target Token Embeddings + Positional Encoding
        Matrix tgtEmb = targetEmbeddings.embedSequence(targetIds);
        tgtEmbPos = targetPosEncoding.forward(tgtEmb, training);

        // Decoder Forward
        decoderOut = decoder.forward(tgtEmbPos, encoderOut, crossMask, decSelfMask, training);

        // Last hidden decoder's output logits
        logits = projectionLayer.forward(decoderOut.transpose(), training);

        return logits.transpose();
    }

    public Matrix backward(Matrix dLogits) {

        // Last Linear projection layer
        Matrix dDecOut = projectionLayer.backwardUpstream(dLogits.transpose());

        // Decoder
        DecoderBlock.Grad2 gDec = decoder.backward(dDecOut.transpose());
        Matrix dTgtEmbPos = gDec.dX;            // to previous decoder layer
        Matrix dEncOutSum = gDec.dEncOut;       // to last hidden encoder layer

        // Encoder
        Matrix dSrcEmbPos = encoder.backward(dEncOutSum);

        // Backpropagates through Positional encoding layer (to TokenEmbeddings)
        Matrix dTgtEmb = targetPosEncoding.backward(dTgtEmbPos);
        Matrix dSrcEmb = sourcePosEncoding.backward(dSrcEmbPos);

        // Token Embeddings
        targetEmbeddings.backward(targetIds, dTgtEmb, true);
        sourceEmbeddings.backward(sourceIds, dSrcEmb, true);

        return dSrcEmb;
    }

    public void update() {
        // Parameters update
        sourceEmbeddings.update();
        targetEmbeddings.update();
        encoder.update();
        decoder.update();
        projectionLayer.update();
    }


}
